"""AOP-Wiki RDF Dashboard - Shared Plot Utilities and Constants.

This module contains all shared utilities, configuration, constants, and helper
functions used across the AOP-Wiki RDF Dashboard plotting system. It provides
a centralized location for common functionality to ensure consistency and
maintainability across historical trends and latest snapshot visualizations.

Core Components:
    - SPARQL query execution with retry logic and error handling
    - Brand color palette and styling constants
    - Data processing utilities for RDF query results
    - Error handling and fallback visualization generation
    - Performance monitoring and safe execution wrappers
    - Global data caching system for CSV export functionality

SPARQL Integration:
    - Endpoint: Configurable via Config.SPARQL_ENDPOINT
    - Retry Logic: Exponential backoff with configurable attempts
    - Health Monitoring: Connection status and performance tracking
    - Error Handling: Graceful degradation with fallback visualizations
    - Query Optimization: Efficient RDF graph filtering and aggregation

Performance Features:
    - Global data caching for CSV exports (_plot_data_cache)
    - Configurable timeouts and retry mechanisms
    - Parallel execution support via safe_plot_execution()
    - Performance monitoring and logging
    - Memory-efficient data processing

Usage Examples:
    Basic SPARQL query:
    >>> results = run_sparql_query_with_retry(query)
    >>> df = extract_counts(results, "count")

    Safe plot execution:
    >>> result = safe_plot_execution(plot_function)

    CSV data access:
    >>> from plots.shared import _plot_data_cache
    >>> if 'entity_counts' in _plot_data_cache:
    ...     df = _plot_data_cache['entity_counts']

Error Handling:
    All functions include comprehensive error handling:
    - SPARQL connection failures
    - Data processing errors
    - Visualization generation issues
    - Fallback plot generation for graceful degradation

Author:
    Marvin Martens
"""

import os
import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from SPARQLWrapper import SPARQLWrapper, JSON, POST, SPARQLExceptions
import time
import logging
import functools
import threading
import warnings
from collections import OrderedDict
import socket
import urllib.error
import requests
from typing import List, Dict, Any, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse
from config import Config
from . import query_store

logger = logging.getLogger(__name__)

# The curated predicate labels, next to the package so no reader depends on
# the working directory (#285).
PROPERTY_LABELS_CSV = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "property_labels.csv")

class VersionedPlotCache:
    """Cache with TTL expiry, max-version cap, and pinned latest version.

    - Latest/current version is pinned and never evicted
    - Historical versions follow TTL + max cap rules
    - Evicts oldest historical entry when cap is reached
    - Thread-safe for concurrent access from Gunicorn gthread workers
    - Supports dict-like [] access for backward compatibility
    """

    # A key ending in _YYYY-MM-DD is a versioned historical snapshot subject to
    # TTL + cap eviction. Everything else (startup trend figures like
    # 'main_graph_absolute', default latest views like 'latest_entity_counts')
    # is a singleton computed once and must never expire.
    _VERSION_SUFFIX_RE = re.compile(r'_\d{4}-\d{2}-\d{2}$')

    def __init__(self, max_versions: int = 5, ttl_seconds: int = 1800):
        self._data = OrderedDict()          # key -> (value, timestamp)
        self._pinned_prefix = None           # e.g., "2025-07-01"
        self._max_versions = max_versions
        self._ttl = ttl_seconds
        self._lock = threading.Lock()

    def pin_version(self, version: str):
        """Pin a version so its entries are never evicted."""
        self._pinned_prefix = version

    def get(self, key: str, default=None):
        with self._lock:
            if key not in self._data:
                return default
            value, ts = self._data[key]
            # Check TTL for non-pinned entries
            if not self._is_pinned(key) and time.time() - ts > self._ttl:
                del self._data[key]
                return default
            # Move to end (most recently used)
            self._data.move_to_end(key)
            return value

    def set(self, key: str, value):
        with self._lock:
            self._data[key] = (value, time.time())
            self._data.move_to_end(key)
            self._evict_if_needed()

    def __contains__(self, key):
        with self._lock:
            if key not in self._data:
                return False
            value, ts = self._data[key]
            # Check TTL for non-pinned entries
            if not self._is_pinned(key) and time.time() - ts > self._ttl:
                del self._data[key]
                return False
            return True

    def __setitem__(self, key, value):
        self.set(key, value)

    def __getitem__(self, key):
        result = self.get(key)
        if result is None and key not in self._data:
            raise KeyError(key)
        return result

    def keys(self):
        """Return keys, filtering out expired entries."""
        with self._lock:
            now = time.time()
            valid_keys = []
            expired_keys = []
            for k in self._data:
                value, ts = self._data[k]
                if not self._is_pinned(k) and now - ts > self._ttl:
                    expired_keys.append(k)
                else:
                    valid_keys.append(k)
            for k in expired_keys:
                del self._data[k]
            return valid_keys

    def clear(self):
        """Clear all cached entries."""
        with self._lock:
            self._data.clear()

    def _is_pinned(self, key: str) -> bool:
        # Singleton figures carry no version-date suffix: the startup-computed
        # trend figures and the default (no-version) latest views. They are
        # computed once and never change, so they must never expire — otherwise
        # their PNG/SVG downloads 404 after the TTL, since trend plots serve
        # pre-rendered HTML and never repopulate the figure cache on view (#146).
        if not self._VERSION_SUFFIX_RE.search(key):
            return True
        # Versioned historical entries are pinned only while they match the
        # current (latest) version; older versions follow TTL + cap eviction.
        return self._pinned_prefix is not None and self._pinned_prefix in key

    def _evict_if_needed(self):
        """Evict oldest non-pinned entries when over version cap."""
        # Count distinct versions (extract version from keys like 'latest_entity_counts_2024-01-15')
        versions = set()
        for k in self._data:
            parts = k.rsplit('_', 1)
            if len(parts) > 1 and '-' in parts[-1]:
                versions.add(parts[-1])

        while len(versions) > self._max_versions:
            # Find oldest non-pinned entry
            for k in list(self._data.keys()):
                if not self._is_pinned(k):
                    del self._data[k]
                    parts = k.rsplit('_', 1)
                    if len(parts) > 1:
                        versions.discard(parts[-1])
                    break
            else:
                break  # All entries are pinned


# Validate configuration on import
if not Config.validate_config():
    logger.error("Invalid configuration detected, using defaults")

# OECD status is an *ordinal* scale — curation maturity, not an arbitrary set.
# Pass this as a Plotly `category_orders` entry wherever status appears on an
# axis or in a legend, so the axis order carries meaning and sibling charts stay
# comparable. Without it, order falls out of DataFrame insertion order and two
# charts of the same shape can disagree (issue #128).
# Verified against the 2026-07-01 graph: these are the only four values.
# Statuses absent from this list are appended by Plotly rather than dropped, so
# a new OECD status will still render — just re-order this list when one appears.
OECD_STATUS_ORDER = [
    "No Status",
    "Under Development",
    "Under Review",
    "WPHA/WNT Endorsed",
]

# Property types ordered core → peripheral, matching how the completeness charts
# are read: is the entity identified at all, then described, then contextualised,
# then assessed, then book-kept.
PROPERTY_TYPE_ORDER = [
    "Essential",
    "Content",
    "Context",
    "Assessment",
    "Metadata",
]

# The one namespace → ontology-label map every ontology view buckets with
# (issue #155). Before this, six views carried five different lists and folded
# whatever they missed into OTHER. Measured on the 2026-10-01 and 2018-04-01
# graphs over aopo:hasProcess ∪ aopo:hasObject: these are every namespace in
# use, largest first. aopo:hasAction holds only literals ("increased", ...), so
# there are no PATO IRIs to bucket. A namespace not listed here lands in
# ONTOLOGY_OTHER; add it when one shows up there. Labels follow the terms' own
# dc:source values, so SPARQL-bucketed and dc:source-labelled views agree.
_OBO = "http://purl.obolibrary.org/obo/"
ONTOLOGY_NAMESPACES = [
    ("GO", _OBO + "GO_"),
    ("PR", _OBO + "PR_"),
    ("MP", _OBO + "MP_"),
    ("CHEBI", _OBO + "CHEBI_"),
    ("MESH", "http://purl.org/commons/record/mesh/"),
    ("UBERON", _OBO + "UBERON_"),
    ("CL", _OBO + "CL_"),
    ("HP", _OBO + "HP_"),
    ("FMA", _OBO + "FMA_"),
    ("VT", _OBO + "VT_"),
    ("NBO", _OBO + "NBO_"),
    ("MI", _OBO + "MI_"),
    ("PCO", _OBO + "PCO_"),
    ("IDO", _OBO + "IDO_"),
    ("RBO", _OBO + "RBO_"),
    ("NCI", "http://ncicb.nci.nih.gov/xml/owl/EVS/Thesaurus.owl#"),
]
ONTOLOGY_OTHER = "OTHER"


def ontology_bucket(iri: str) -> str:
    """Ontology label for a term IRI, by the same rule as ``ontology_bucket_sparql``."""
    for label, prefix in ONTOLOGY_NAMESPACES:
        if iri.startswith(prefix):
            return label
    return ONTOLOGY_OTHER


def ontology_bucket_sparql(var: str, indent: str = "      ") -> str:
    """SPARQL expression mapping ``?var`` to its ontology label (nested IF/STRSTARTS).

    Use as ``BIND(<expr> AS ?ontology)`` together with ``FILTER(isIRI(?var))``,
    so literal-valued annotations are not counted as OTHER. One IF per line,
    continuation lines prefixed with ``indent``, so disclosed queries stay readable.
    """
    lines = [f'IF(STRSTARTS(STR(?{var}), "{prefix}"), "{label}",'
             for label, prefix in ONTOLOGY_NAMESPACES]
    closing = ")" * len(ONTOLOGY_NAMESPACES)
    return ("\n" + indent).join(lines) + f' "{ONTOLOGY_OTHER}"{closing}'

SPARQL_ENDPOINT = Config.SPARQL_ENDPOINT
MAX_RETRIES = Config.SPARQL_MAX_RETRIES
RETRY_DELAY = Config.SPARQL_RETRY_DELAY
TIMEOUT = Config.SPARQL_TIMEOUT

# Read-only here; scripts/build_query_store.py reconfigures it as the writer (#179).
query_store.configure(Config.QUERY_STORE_DIR or None,
                      manifest_ttl=Config.QUERY_STORE_MANIFEST_TTL)

# Official House Style Color Palette — single source of truth for all chart colors
BRAND_COLORS = {
    'primary': '#29235C',      # VHP4Safety deep purple
    'magenta': '#E6007E',      # VHP4Safety magenta (CTA)
    'blue': '#307BBF',         # VHP4Safety blue (navigation)
    'light_blue': '#009FE3',   # VHP4Safety light blue
    'orange': '#EB5B25',       # VHP4Safety orange
    'sky_blue': '#93D5F6',     # VHP4Safety sky blue
    'deep_magenta': '#9A1C57', # Deep magenta accent
    'teal': '#45A6B2',         # Teal accent
    'dark_teal': '#005A6C',    # Dark teal
    'violet': '#64358C',       # Violet accent
    'warm_pink': '#B81178',    # Warm pink accent
    # VHP4Safety brand categorical palette. Multi-series charts that outrun this
    # palette must add marker-SHAPE differentiation (see _MARKER_SYMBOLS / the
    # property-presence and organ-coverage charts) rather than swap in non-brand
    # colours — brand consistency over hue separation is a deliberate house call.
    'palette': [
        '#29235C', '#E6007E', '#307BBF', '#009FE3', '#EB5B25',
        '#93D5F6', '#9A1C57', '#45A6B2', '#B81178', '#005A6C', '#64358C',
    ],
    # OECD Status color mapping — consistent across all OECD-related plots.
    # Covers every status present across the 2018–2026 snapshots (the version
    # selector renders historical graphs, which use older EAGMST/TFHA vocabulary
    # no longer in the current release) plus the synthetic 'No Status' the code
    # assigns to AOPs with no status. Verified against all graphs (2026-07): the
    # eight real statuses below are exactly those in the data. Keep in sync if
    # the OECD vocabulary changes. Ordered by rough workflow maturity so the
    # colour progression reads sensibly (#139).
    'oecd_status': {
        'No Status': '#BFBFBF',                    # light grey — no status assigned
        'Included in OECD Work Plan': '#93D5F6',   # sky blue — earliest stage
        'Under Development': '#009FE3',            # light blue
        'Under Review': '#307BBF',                 # blue
        'EAGMST Under Review': '#45A6B2',          # teal — EAGMST review variant
        'EAGMST Approved': '#EB5B25',              # orange — approved
        'TFHA/WNT Endorsed': '#29235C',            # deep purple — endorsed (legacy label)
        'WPHA/WNT Endorsed': '#E6007E',            # magenta — endorsed (current label)
        'Archived': '#4D4D4D',                     # charcoal — retired (kept clearly darker than 'No Status' so the two greys don't merge in stacked areas, #plot-review)
    },
    # Legacy aliases for backward compatibility
    'secondary': '#E6007E',
    'accent': '#307BBF',
    'light': '#93D5F6',
    'content': '#EB5B25',
    # Property type colors using house style palette
    'type_colors': {
        'Essential': '#29235C',    # Primary Dark
        'Metadata': '#E6007E',     # Primary Magenta
        'Content': '#EB5B25',      # Orange
        'Context': '#93D5F6',      # Sky Blue
        'Assessment': '#307BBF',   # Primary Blue
        'Structure': '#45A6B2'     # Teal
    },
    # Network graph role colors — MIE/KE/AO node differentiation
    'network_roles': {
        'MIE': '#EB5B25',   # orange - molecular initiating event
        'KE': '#307BBF',    # blue - key event (intermediate)
        'AO': '#E6007E',    # magenta - adverse outcome
    },
}

# VHP4Safety Plotly custom template — registered as default so all figures get brand styling
_vhp4safety_template = go.layout.Template(
    layout=go.Layout(
        colorway=BRAND_COLORS['palette'],
        font=dict(family="Arial, sans-serif", size=13, color=BRAND_COLORS['primary']),
        paper_bgcolor="white",
        plot_bgcolor="white",
        hovermode="x unified",
        autosize=True,
        margin=dict(l=60, r=30, t=50, b=60),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1.0,
            xanchor="left",
            x=1.02,
            font=dict(size=12),
        ),
        xaxis=dict(
            gridcolor="#e0e0e0",
            linecolor="#cccccc",
            zeroline=False,
            tickfont=dict(size=12),
        ),
        yaxis=dict(
            gridcolor="#e0e0e0",
            linecolor="#cccccc",
            zeroline=False,
            tickfont=dict(size=12),
        ),
    )
)

pio.templates["vhp4safety"] = _vhp4safety_template
pio.templates.default = "plotly_white+vhp4safety"

# Standardized Plotly HTML config for all to_html() calls.
# The Plotly camera (toImage) is intentionally removed: image downloads go
# through the HTML PNG/SVG/CSV export routes, which render each figure at its
# own dimensions instead of a fixed, hard-coded size.
PLOTLY_HTML_CONFIG = {
    "responsive": True,
    "displayModeBar": "hover",
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "toImage"],
}

# Legacy alias for backward compatibility (old name: config)
config = PLOTLY_HTML_CONFIG


# plotly>=6 encodes numeric arrays as base64 typed arrays ({"dtype", "bdata"}). The
# browser JS reads trace arrays from the figure (bump, heatmap, trend links), so the
# figures it is sent keep plain lists, as before #267. Image export takes the figure
# as it is.
_TYPED_ARRAY_DTYPES = {
    "f8": "float64", "f4": "float32", "i1": "int8", "u1": "uint8", "u1c": "uint8",
    "i2": "int16", "u2": "uint16", "i4": "int32", "u4": "uint32",
}


def _plain_arrays(obj):
    if isinstance(obj, dict):
        if "bdata" in obj and obj.get("dtype") in _TYPED_ARRAY_DTYPES and set(obj) <= {"bdata", "dtype", "shape"}:
            import base64
            import numpy as np
            arr = np.frombuffer(base64.b64decode(obj["bdata"]), dtype=_TYPED_ARRAY_DTYPES[obj["dtype"]])
            if "shape" in obj:
                arr = arr.reshape([int(n) for n in str(obj["shape"]).split(",")])
            return arr.tolist()
        return {k: _plain_arrays(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain_arrays(v) for v in obj]
    return obj


def plain_figure(fig) -> dict:
    """The figure as a dict with plain lists instead of base64 typed arrays."""
    return _plain_arrays(fig.to_dict() if hasattr(fig, "to_dict") else fig)


def render_plot_html(fig, include_plotlyjs=False):
    """Render a Plotly figure to HTML with standardized config.

    Uses shared PLOTLY_HTML_CONFIG for consistent toolbar behavior
    (hidden until hover, no Plotly logo, responsive sizing).
    """
    return pio.to_html(
        plain_figure(fig),
        full_html=False,
        include_plotlyjs=include_plotlyjs,
        config=PLOTLY_HTML_CONFIG,
        validate=False,
    )

# Global data cache for CSV export functionality (TTL + LRU eviction, pinned latest version)
_plot_data_cache = VersionedPlotCache(max_versions=5, ttl_seconds=1800)
_plot_figure_cache = VersionedPlotCache(max_versions=5, ttl_seconds=1800)


# --- Cache rewarming -------------------------------------------------------
# These caches are per-process dicts. Gunicorn runs 2 workers with preload_app,
# so only entries populated *before* the fork (the startup plot computation) are
# shared via copy-on-write. Anything computed lazily afterwards — a plot first
# rendered through /api/plot/<name>, or any ?version=YYYY-MM-DD render — lands in
# exactly one worker's cache. A follow-up /download/... request is load-balanced
# independently, so roughly half of them hit the worker that never rendered that
# plot and used to 404 with "No data available".
#
# Rather than share state across processes, exports re-run the plot function on a
# miss: the plot functions are idempotent and populate both caches as a side
# effect, so one extra SPARQL round-trip makes the export self-healing in any
# worker. This also covers TTL-evicted historical versions, which #146's pinning
# deliberately does not protect.
_cache_rewarm_hook = None
_rewarm_locks: Dict[str, threading.Lock] = {}
_rewarm_locks_guard = threading.Lock()


def register_cache_rewarm(hook) -> None:
    """Register the callable used to recompute a plot when an export misses.

    Args:
        hook: callable taking a cache key (e.g. 'latest_ke_reuse_2026-07-01')
            and recomputing that plot so it repopulates the caches. It should
            return True if it recognised and recomputed the key.
    """
    global _cache_rewarm_hook
    _cache_rewarm_hook = hook


def _rewarm_cache_key(cache: VersionedPlotCache, key: str) -> bool:
    """Recompute `key` via the registered hook. Returns True if it is now cached.

    Serialised per key so a burst of CSV/PNG/SVG clicks triggers one recompute
    rather than three. Never raises — a failed rewarm degrades to the old
    "not available" response.
    """
    if _cache_rewarm_hook is None:
        return False

    with _rewarm_locks_guard:
        lock = _rewarm_locks.setdefault(key, threading.Lock())

    with lock:
        # Another thread may have rewarmed this key while we waited for the lock.
        if key in cache:
            return True
        try:
            logger.info(f"Export cache miss for {key} — recomputing")
            _cache_rewarm_hook(key)
        except Exception as e:
            logger.error(f"Cache rewarm failed for {key}: {e}")
            return False

    return key in cache


# Public name for routes that read a cache directly (e.g. /api/plot-data).
rewarm_cache_key = _rewarm_cache_key


def safe_read_csv(filename: str, default_data: Optional[List[Dict]] = None) -> pd.DataFrame:
    """Safely read CSV file with comprehensive error handling and fallback data.

    Provides robust CSV file reading with graceful error handling for missing files,
    corrupted data, or permission issues. Uses fallback data when the primary file
    cannot be read, ensuring the application continues to function even when
    configuration files are unavailable.

    Args:
        filename (str): Path to the CSV file to read. Can be relative or absolute.
        default_data (Optional[List[Dict]]): Fallback data as list of dictionaries
            to use if file reading fails. Each dictionary represents a row.
            If None, returns empty DataFrame on failure.

    Returns:
        pd.DataFrame: Loaded CSV data as DataFrame, fallback data, or empty DataFrame.
            Column structure depends on the CSV content or default_data structure.

    Error Handling:
        - FileNotFoundError: Logs warning and uses fallback data
        - PermissionError: Logs error and uses fallback data
        - pd.errors.ParserError: Logs error and uses fallback data
        - UnicodeDecodeError: Logs error and uses fallback data
        - Any other Exception: Logs error and uses fallback data

    Example:
        >>> # Read property labels with fallback
        >>> default_props = [
        ...     {"uri": "http://purl.org/dc/elements/1.1/title",
        ...      "label": "Title", "type": "Essential"}
        ... ]
        >>> df = safe_read_csv("property_labels.csv", default_props)
        >>> print(f"Loaded {len(df)} properties")

        >>> # Read without fallback
        >>> df = safe_read_csv("optional_config.csv")
        >>> if df.empty:
        ...     print("No configuration data available")

    Note:
        This function is designed for configuration files that may not always
        be present. It prioritizes application stability over strict file
        requirements.
    """
    try:
        return pd.read_csv(filename)
    except FileNotFoundError:
        logger.warning(f"File {filename} not found, using fallback data")
        if default_data:
            return pd.DataFrame(default_data)
        return pd.DataFrame()
    except Exception as e:
        logger.error(f"Error reading {filename}: {str(e)}")
        if default_data:
            return pd.DataFrame(default_data)
        return pd.DataFrame()


def filter_properties_for_entity(df: pd.DataFrame, entity_type: str) -> pd.DataFrame:
    """Rows of a property_labels.csv frame whose ``applies_to`` lists the entity type.

    ``applies_to`` is pipe-separated ("AOP|KE|KER"), so it is split and compared
    whole. A substring test lets "KE" match "KER", which puts the KER-only
    properties in the Key Event denominator (#304). Case-insensitive.
    """
    wanted = entity_type.strip().upper()
    applies_to = df['applies_to'].fillna('').astype(str)
    return df[applies_to.map(
        lambda cell: wanted in {part.strip().upper() for part in cell.split('|')}
    ).astype(bool)]


def get_properties_for_entity(entity_type: str) -> Dict[str, List[Dict[str, str]]]:
    """Get properties for a specific entity type, grouped by property category.

    Reads property_labels.csv and filters properties based on the applies_to column,
    then groups them by type (Essential, Content, Context, Assessment, Metadata).

    Args:
        entity_type (str): Entity type to filter by (AOP, KE, KER, or Stressor).
            Case-insensitive.

    Returns:
        Dict[str, List[Dict[str, str]]]: Dictionary with property types as keys
            (Essential, Content, Context, Assessment, Metadata) and lists of
            property dictionaries as values. Each property dict contains:
            - uri: Property URI
            - label: Human-readable label
            - type: Property category
            - applies_to: Pipe-separated entity types

    Example:
        >>> props = get_properties_for_entity('KE')
        >>> essential_props = props.get('Essential', [])
        >>> print(f"KE has {len(essential_props)} essential properties")
        >>> for prop in essential_props:
        ...     print(f"  - {prop['label']}")

    Note:
        Properties with applies_to="NONE" are excluded from all entity types.
        Properties are included if entity_type appears in the pipe-separated
        applies_to column (e.g., "AOP|KE|KER" includes AOP, KE, and KER).
    """
    # Read property labels CSV
    df = safe_read_csv(PROPERTY_LABELS_CSV)

    if df.empty:
        logger.warning("property_labels.csv is empty or could not be read")
        return {}

    filtered_df = filter_properties_for_entity(df, entity_type)

    # Group by property type
    grouped = {}
    property_types = ['Essential', 'Content', 'Context', 'Assessment', 'Metadata']

    for prop_type in property_types:
        type_df = filtered_df[filtered_df['type'] == prop_type]
        if not type_df.empty:
            grouped[prop_type] = type_df.to_dict('records')
        else:
            grouped[prop_type] = []

    return grouped


_endpoint_health_cache: Dict[str, Any] = {}


def check_sparql_endpoint_health() -> bool:
    """Check if SPARQL endpoint is accessible and responsive.

    Performs a lightweight health check on the configured SPARQL endpoint by
    executing a simple test query. This function validates both connectivity
    and basic query functionality, providing essential health monitoring
    capabilities for the application.

    Health Check Process:
        1. Validates SPARQL endpoint URL format and scheme
        2. Asks whether any AOP-Wiki graph holds an AOP (READINESS_QUERY)
        3. Verifies response within timeout period
        4. Confirms valid JSON response format

    Returns:
        bool: True if endpoint is healthy and responsive, False otherwise.
            Logs appropriate messages for both success and failure cases.

    Test Query:
        READINESS_QUERY, an ASK against real AOP-Wiki data (cheap; uses the
        type index). The answer is memoized for 15 seconds.

    Error Conditions:
        - Invalid URL format or scheme
        - Network connectivity issues
        - SPARQL endpoint not responding
        - Query execution timeout
        - Invalid response format
        - Server errors (500, 503, etc.)

    Example:
        >>> if check_sparql_endpoint_health():
        ...     print("SPARQL endpoint is ready")
        ...     # Proceed with data queries
        ... else:
        ...     print("SPARQL endpoint is unavailable")
        ...     # Use fallback data or cached results

    Usage:
        Called during application startup and by health check endpoints
        to ensure SPARQL connectivity before attempting data queries.

    Performance:
        - Uses 10-second timeout for quick response
        - Minimal query load on the SPARQL endpoint
        - Designed for frequent health monitoring

    Note:
        This function logs all outcomes (success/failure) and is safe
        to call repeatedly for monitoring purposes.
    """
    try:
        parsed_url = urlparse(SPARQL_ENDPOINT)
        if parsed_url.scheme not in ['http', 'https']:
            logger.error(f"Invalid SPARQL endpoint URL: {SPARQL_ENDPOINT}")
            return False

        # The readiness ASK (defined below) instead of a COUNT(*) over every
        # triple: /health is polled every 30 s and that count scanned the whole
        # 5.9M-triple store each time (#177). Memoized for a few seconds.
        now = time.monotonic()
        cached = _endpoint_health_cache.get('result')
        if cached is not None and now - _endpoint_health_cache['at'] < 15:
            return cached
        sparql = SPARQLWrapper(SPARQL_ENDPOINT)
        sparql.setTimeout(10)
        sparql.setReturnFormat(JSON)
        sparql.setQuery(READINESS_QUERY)
        healthy = bool(sparql.query().convert().get('boolean'))
        _endpoint_health_cache.update(result=healthy, at=now)
        if not healthy:
            logger.warning("SPARQL endpoint answered but holds no AOP-Wiki data")
        return healthy

    except Exception as e:
        logger.error(f"SPARQL endpoint health check failed: {str(e)}")
        return False


# Exercises the data itself rather than just HTTP: a Virtuoso that has only
# just come online can answer `?s ?p ?o` while still returning nothing (or
# SP030 prefix errors) for real queries (#157). Full IRI, so it does not
# depend on any prefix being registered server-side.
READINESS_QUERY = """
ASK {
    GRAPH ?graph { ?aop a <http://aopkb.org/aop_ontology#AdverseOutcomePathway> . }
    FILTER(STRSTARTS(STR(?graph), "http://aopwiki.org/graph/"))
}
"""


def wait_for_sparql_ready(timeout: int = None, interval: int = None) -> bool:
    """Block until the endpoint returns AOP-Wiki data, or until `timeout` passes.

    Args:
        timeout: seconds to keep trying (default Config.STARTUP_READY_TIMEOUT).
        interval: seconds between attempts (default Config.STARTUP_READY_INTERVAL).

    Returns:
        bool: True once the readiness query answers true; False on timeout.
    """
    timeout = Config.STARTUP_READY_TIMEOUT if timeout is None else timeout
    interval = Config.STARTUP_READY_INTERVAL if interval is None else interval
    deadline = time.time() + timeout
    attempt = 0

    while True:
        attempt += 1
        try:
            sparql = SPARQLWrapper(SPARQL_ENDPOINT)
            sparql.setTimeout(10)
            sparql.setReturnFormat(JSON)
            sparql.setQuery(READINESS_QUERY)
            if sparql.query().convert().get("boolean") is True:
                logger.info(f"SPARQL endpoint ready after {attempt} attempt(s)")
                return True
            reason = "no AOP-Wiki graphs yet"
        except Exception as e:
            reason = str(e).splitlines()[0][:200]

        if time.time() + interval > deadline:
            logger.error(f"SPARQL endpoint not ready after {timeout}s ({reason}); continuing degraded")
            return False
        logger.warning(f"SPARQL endpoint not ready (attempt {attempt}: {reason}); retrying in {interval}s")
        time.sleep(interval)


# Namespaces the plot queries use. Declared client-side so queries do not
# depend on Virtuoso's persistent namespace table, which is not guaranteed
# to be in place the instant the server starts answering (#157). IRIs match
# the @prefix block of AOPWikiRDF.ttl.
SPARQL_PREFIXES = {
    "aopo": "http://aopkb.org/aop_ontology#",
    "nci": "http://ncicb.nci.nih.gov/xml/owl/EVS/Thesaurus.owl#",
    "dc": "http://purl.org/dc/elements/1.1/",
    "dcterms": "http://purl.org/dc/terms/",
    "foaf": "http://xmlns.com/foaf/0.1/",
    "obo": "http://purl.obolibrary.org/obo/",
    "edam": "http://edamontology.org/",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
}
_PREFIX_DECL_RE = re.compile(r'PREFIX\s+([A-Za-z][\w-]*)\s*:', re.IGNORECASE)
_IRI_RE = re.compile(r'<[^<>\s]*>')


def add_missing_prefixes(query: str) -> str:
    """Prepend PREFIX declarations for known namespaces the query uses but does not declare.

    Prefixes the query already declares are left alone, so an explicit
    declaration always wins and nothing is declared twice.
    """
    declared = {p.lower() for p in _PREFIX_DECL_RE.findall(query)}
    # Ignore full IRIs so e.g. <http://purl.org/dc/...> cannot look like a use of `dc:`.
    body = _IRI_RE.sub(' ', query)
    missing = [
        prefix for prefix in SPARQL_PREFIXES
        if prefix not in declared and re.search(rf'(?<![\w:/#?]){prefix}:', body)
    ]
    if not missing:
        return query
    block = "\n".join(f"PREFIX {p}: <{SPARQL_PREFIXES[p]}>" for p in missing)
    return f"{block}\n{query}"


class SparqlUnavailable(RuntimeError):
    """A SPARQL query could not be answered (#167).

    Raised instead of returning ``[]``, so a failed query can't be mistaken for
    an empty result and cached as data. Plot functions let it propagate: the
    caller (startup, ``/api/plot``, an export rewarm) shows a fallback or an
    error and caches nothing, and the plot is recomputed on a later request.
    """


# HTTP statuses worth retrying: the proxy or Virtuoso is briefly unavailable
# (#282). 500 already arrives as SPARQLWrapper's EndPointInternalError.
TRANSIENT_HTTP_CODES = frozenset({502, 503, 504})


def is_transient_transport_error(exc: BaseException) -> bool:
    """True when a transport-level failure may clear on retry (#282).

    An ``HTTPError`` is transient only for 502/503/504; a 400 or any other
    status means the request itself is wrong. Other ``URLError``s (connection
    refused, DNS), ``socket.timeout`` and ``ConnectionError`` are transient.
    """
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in TRANSIENT_HTTP_CODES
    return isinstance(exc, (urllib.error.URLError, socket.timeout, ConnectionError))


def run_sparql_query_with_retry(query: str, max_retries: int = MAX_RETRIES,
                                use_post: bool = False) -> List[Dict[str, Any]]:
    """Execute SPARQL query with comprehensive retry logic and error handling.

    Provides robust SPARQL query execution with exponential backoff retry logic,
    comprehensive error classification, and performance monitoring. This is the
    primary interface for all SPARQL operations in the application.

    Args:
        query (str): SPARQL query string to execute. Should be valid SPARQL syntax.
        max_retries (int, optional): Maximum number of retry attempts.
            Defaults to Config.SPARQL_MAX_RETRIES (typically 3).
        use_post (bool, optional): Send the query as a POST body instead of in
            the URL. Needed for queries with a long VALUES block: Virtuoso
            truncates an over-long GET and answers with a syntax error, which
            the retry logic correctly refuses to retry. Defaults to False so
            every existing caller keeps its current transport.

    Returns:
        List[Dict[str, Any]]: List of result bindings from the SPARQL query.
            Each dictionary represents one result row with variable bindings.
            An empty list means the query genuinely matched nothing.

    Raises:
        SparqlUnavailable: The query failed after all retries, or failed in a
            way retrying can't fix (bad syntax, endpoint not found) (#167).

    Query Execution Process:
        1. Validates and prepares SPARQL query
        2. Configures SPARQLWrapper with timeout settings
        3. Executes query with performance monitoring
        4. Handles various error conditions with appropriate retry logic
        5. Returns parsed JSON results, or raises SparqlUnavailable on failure

    Retry Logic:
        - Exponential backoff: delay increases with each retry attempt
        - Syntax errors (QueryBadFormed): No retry, immediate failure
        - Endpoint errors (EndPointNotFound): No retry, immediate failure
        - Network/timeout errors: Full retry with backoff
        - HTTP 502/503/504, URLError, socket.timeout, ConnectionError: retry
          with backoff; any other raw HTTPError (e.g. 400): no retry (#282)
        - Other exceptions: no retry

    Error Classification:
        - SPARQLExceptions.QueryBadFormed: Query syntax errors (no retry)
        - SPARQLExceptions.EndPointNotFound: Endpoint unavailable (no retry)
        - SPARQLWrapperException: SPARQL-specific errors (retry with backoff)
        - requests.exceptions.RequestException: Network issues (retry with backoff)
        - Exception: Unexpected errors (single retry)

    Performance Monitoring:
        - Execution time tracking and logging
        - Slow query detection (>10 seconds)
        - Success/failure rate monitoring
        - Retry attempt logging

    Example:
        >>> # Basic query execution
        >>> query = '''
        ... SELECT ?graph (COUNT(?aop) AS ?count)
        ... WHERE {
        ...     GRAPH ?graph { ?aop a aopo:AdverseOutcomePathway . }
        ... }
        ... GROUP BY ?graph
        ... '''
        >>> results = run_sparql_query_with_retry(query)
        >>> print(f"Retrieved {len(results)} results")

        >>> # With custom retry count
        >>> results = run_sparql_query_with_retry(query, max_retries=5)

    Configuration:
        Uses Config parameters for:
        - SPARQL_TIMEOUT: Query timeout in seconds
        - SPARQL_RETRY_DELAY: Base delay between retries
        - SPARQL_ENDPOINT: Target SPARQL endpoint URL

    Logging:
        - Info: Successful queries with execution time and result count
        - Warning: Individual retry attempts with error details
        - Error: Final failure after all retries exhausted

    Note:
        This function is the foundation for all SPARQL operations and is
        designed to be resilient against temporary network issues while
        failing fast for permanent errors like syntax problems.
    """
    last_exception = None
    query = add_missing_prefixes(query)

    # Answer from the persistent query store when it holds this query at the
    # current graph fingerprints (#179); the build job also writes to it.
    store = query_store.active_store()
    if store is not None:
        stored = store.get(query)
        if stored is not None:
            return stored

    for attempt in range(max_retries):
        try:
            start_time = time.time()
            sparql = SPARQLWrapper(SPARQL_ENDPOINT)
            sparql.setTimeout(TIMEOUT)
            sparql.setReturnFormat(JSON)
            sparql.setQuery(query)
            if use_post:
                sparql.setMethod(POST)

            result = sparql.query().convert()
            execution_time = time.time() - start_time

            if execution_time > 10:
                logger.warning(f"Slow query execution: {execution_time:.2f}s")

            bindings = result.get("results", {}).get("bindings", [])
            logger.info(f"Query executed successfully, returned {len(bindings)} results")
            if len(bindings) >= Config.SPARQL_RESULT_ROW_CAP:
                # Virtuoso truncates silently at ResultSetMaxRows (#173).
                logger.error(
                    f"Query returned {len(bindings)} rows, at the endpoint's row cap "
                    f"({Config.SPARQL_RESULT_ROW_CAP}); the result is probably "
                    f"truncated. Query starts: {query.strip()[:120]!r}"
                )
            if store is not None and query_store.is_writable():
                store.put(query, bindings)
            return bindings

        except SPARQLExceptions.QueryBadFormed as e:
            logger.error(f"Bad SPARQL query: {str(e)}")
            break  # Don't retry for syntax errors

        except SPARQLExceptions.EndPointNotFound as e:
            logger.error(f"SPARQL endpoint not found: {str(e)}")
            last_exception = e
            break  # Don't retry for endpoint errors

        except (SPARQLExceptions.SPARQLWrapperException, requests.exceptions.RequestException) as e:
            last_exception = e
            logger.warning(f"Query attempt {attempt + 1}/{max_retries} failed: {str(e)}")

            if attempt < max_retries - 1:
                time.sleep(RETRY_DELAY * (attempt + 1))  # Exponential backoff

        except (urllib.error.URLError, socket.timeout, ConnectionError) as e:
            # SPARQLWrapper 2.0 re-raises HTTP codes it does not map (502, 503,
            # 504, ...) as a raw urllib HTTPError, and connection failures as
            # URLError (#282). Gateway/overload codes and transport failures are
            # transient; any other HTTP status is a genuine error.
            last_exception = e
            if not is_transient_transport_error(e):
                logger.error(f"SPARQL request failed with a non-retryable error: {str(e)}")
                break
            logger.warning(f"Query attempt {attempt + 1}/{max_retries} failed (transient): {str(e)}")

            if attempt < max_retries - 1:
                time.sleep(RETRY_DELAY * (attempt + 1))

        except Exception as e:
            logger.error(f"Unexpected error in SPARQL query: {str(e)}")
            last_exception = e
            break

    logger.error(f"All {max_retries} query attempts failed. Last error: {str(last_exception)}")
    if store is not None:
        store.failures += 1
    raise SparqlUnavailable(str(last_exception)) from last_exception


def run_sparql_query(query: str, use_post: bool = False) -> List[Dict[str, Any]]:
    """Legacy function for backward compatibility."""
    return run_sparql_query_with_retry(query, use_post=use_post)


def extract_counts(results: List[Dict[str, Any]], var_name: str = "count") -> pd.DataFrame:
    """Extract version and count data from SPARQL query results with robust error handling.

    Processes SPARQL query results to extract version information and count data,
    transforming the raw RDF query results into a clean pandas DataFrame suitable
    for visualization and analysis. Handles various data quality issues and
    provides comprehensive error recovery.

    Args:
        results (List[Dict[str, Any]]): Raw SPARQL query results as returned by
            run_sparql_query_with_retry(). Each dict contains variable bindings.
        var_name (str, optional): Name of the count variable in query results.
            Defaults to "count". Must match the variable name in the SPARQL query.

    Returns:
        pd.DataFrame: Cleaned DataFrame with columns:
            - version (str): RDF graph version extracted from graph URI
            - {var_name} (int): Converted count values
            Returns empty DataFrame if no valid results found.

    Data Processing:
        1. Validates presence of required fields (graph, count variable)
        2. Extracts version from graph URI (last path component)
        3. Converts count strings to integers with validation
        4. Filters out invalid or incomplete records
        5. Returns structured DataFrame or empty DataFrame

    Error Handling:
        - Missing required fields: Logs warning, skips record
        - Invalid URI format: Logs warning, skips record
        - Non-numeric counts: Logs warning, skips record
        - Empty results: Logs warning, returns empty DataFrame
        - Any processing error: Logs error, returns empty DataFrame

    Expected Input Format:
        Each result dict should contain:
        >>> {
        ...     "graph": {"value": "http://aopwiki.org/graph/2024-01-15"},
        ...     "count": {"value": "42"}
        ... }

    Example:
        >>> # Process AOP count results
        >>> sparql_results = run_sparql_query_with_retry(aop_query)
        >>> df = extract_counts(sparql_results, "count")
        >>> print(df.head())
           version  count
        0  2023-01-15     120
        1  2023-06-01     135
        2  2024-01-15     142

        >>> # Process with custom variable name
        >>> df = extract_counts(results, "author_count")
        >>> print(df.columns.tolist())
        ['version', 'author_count']

    Version Extraction:
        - Extracts version from graph URIs like:
          "http://aopwiki.org/graph/2024-01-15" → "2024-01-15"
        - Handles various URI formats robustly
        - Uses the last path component as version identifier

    Data Quality:
        - Validates numeric conversion for all counts
        - Ensures all records have required fields
        - Provides detailed logging for data quality issues
        - Returns consistent DataFrame structure even for edge cases

    Note:
        This function is a critical data processing component used by most
        visualization functions. It ensures data consistency and handles
        the common pattern of version-based count queries.
    """
    if not results:
        logger.warning(f"No results to extract for {var_name}")
        return pd.DataFrame(columns=["version", var_name])

    try:
        data = []
        for r in results:
            if "graph" not in r or var_name not in r:
                logger.warning(f"Missing required fields in result: {r}")
                continue

            try:
                version = r["graph"]["value"].split("/")[-1]
                count = int(r[var_name]["value"])
                data.append({"version": version, var_name: count})
            except (KeyError, ValueError, IndexError) as e:
                logger.warning(f"Error processing result {r}: {str(e)}")
                continue

        if not data:
            logger.warning(f"No valid data extracted for {var_name}")
            return pd.DataFrame(columns=["version", var_name])

        return pd.DataFrame(data)

    except Exception as e:
        logger.error(f"Error in extract_counts: {str(e)}")
        return pd.DataFrame(columns=["version", var_name])


def create_fallback_plot(title: str, error_message: str) -> str:
    """Create a professional fallback visualization when primary data is unavailable.

    Generates a styled error visualization that maintains the dashboard's professional
    appearance when data queries fail or return empty results. This ensures users
    receive clear feedback about data availability issues while preserving the
    overall dashboard layout and user experience.

    Args:
        title (str): Title for the fallback plot, typically describing what
            visualization was attempted. Should be descriptive for user clarity.
        error_message (str): Specific error message explaining why data is
            unavailable. Can be technical (for debugging) or user-friendly.

    Returns:
        str: Complete HTML string containing a styled Plotly error visualization.
            Includes error message, professional styling, and responsive configuration.

    Visualization Features:
        - Clean scatter plot with single point (visually minimal)
        - Prominent error message annotation with styling
        - Professional white template matching dashboard theme
        - Red color scheme indicating error state
        - Hidden axes for clean appearance
        - Responsive configuration for mobile compatibility

    Styling Elements:
        - Large, readable error text (16pt font)
        - Red border and background for error indication
        - Centered annotation positioned prominently
        - Hidden legend and axes for minimalist design
        - Proper margins matching other dashboard plots

    Example Usage:
        >>> # In plot function error handling
        >>> try:
        ...     # Attempt data query and visualization
        ...     results = run_sparql_query(query)
        ...     return generate_plot(results)
        ... except Exception as e:
        ...     return create_fallback_plot("Entity Counts", str(e))

        >>> # Usage with descriptive errors
        >>> if not data_available:
        ...     return create_fallback_plot(
        ...         "AOP Timeline Analysis",
        ...         "SPARQL endpoint unavailable - using cached data"
        ...     )

    Error Message Guidelines:
        - Keep messages informative but not overly technical for end users
        - Include enough detail for debugging when necessary
        - Suggest potential solutions when applicable
        - Maintain professional tone consistent with dashboard

    Integration:
        - Used by safe_plot_execution() for automatic error handling
        - Maintains consistent dashboard layout during failures
        - Preserves user experience with graceful degradation
        - Enables debugging through visible error messages

    Performance:
        - Minimal overhead (single scatter point)
        - Fast rendering with CDN Plotly.js
        - Responsive configuration for all devices
        - No data processing requirements

    Dashboard Consistency:
        - Uses plotly_white template matching other plots
        - Maintains responsive configuration standards
        - Preserves dashboard grid layout and spacing
        - Provides visual continuity during error states

    Note:
        This function is critical for application resilience. It ensures
        that individual plot failures don't break the entire dashboard
        and provides users with clear information about data availability.
    """
    fig = px.scatter(x=[0], y=[0], title=f"{title} - Data Unavailable")
    fig.add_annotation(
        x=0, y=0,
        text=f"Unable to load data: {error_message}",
        showarrow=False,
        font=dict(size=16, color="red"),
        bgcolor="white",
        bordercolor="red",
        borderwidth=2
    )
    fig.update_layout(
        template="plotly_white",
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        autosize=True,
        margin=dict(l=50, r=20, t=50, b=50)
    )
    # Plotly is already on the page (vendored, #175); never pull it from a CDN.
    return render_plot_html(fig)


def safe_plot_execution(plot_func, *args, **kwargs) -> Any:
    """Execute plot functions with comprehensive error handling and performance monitoring.

    Provides a robust wrapper for all visualization functions that ensures graceful
    error handling, performance monitoring, and consistent fallback behavior. This
    function is essential for application stability and enables the parallel plot
    generation system to handle individual failures without affecting overall
    dashboard functionality.

    Args:
        plot_func: The plot function to execute. Should be a callable that
            generates visualizations (e.g., plot_latest_entity_counts).
        *args: Positional arguments to pass to the plot function.
        **kwargs: Keyword arguments to pass to the plot function.

    Returns:
        Any: The result of the plot function execution, typically:
            - str: HTML for single visualizations
            - tuple: Multiple HTML strings for functions with variants
            - tuple with DataFrame: For functions that also return data
        Returns appropriate fallback content if execution fails.

    Error Handling Strategy:
        1. Wraps plot function execution in comprehensive try-catch
        2. Monitors execution time and logs performance warnings
        3. Analyzes function signature to determine expected return type
        4. Generates appropriate fallback content based on expected format
        5. Logs detailed error information for debugging

    Performance Monitoring:
        - Tracks execution time for each plot function
        - Logs function name and timing information
        - Identifies slow-running visualizations (useful for optimization)
        - Provides performance visibility for dashboard tuning

    Fallback Generation:
        Single HTML (str):
            - Returns create_fallback_plot() with error message

        Multiple HTML (tuple of str):
            - Returns tuple of fallback plots matching expected count
            - For functions like plot_main_graph() returning (abs, delta)

        Data + HTML (tuple with DataFrame):
            - Returns fallback plots plus empty DataFrame
            - Maintains expected return structure for data processing

    Function Signature Analysis:
        - Uses function annotations to determine expected return types
        - Handles functions with tuple[str, str] annotations
        - Provides intelligent fallbacks for complex return structures
        - Supports both annotated and non-annotated functions

    Example Usage:
        >>> # Direct execution with error handling
        >>> result = safe_plot_execution(plot_latest_entity_counts)
        >>> if "Data Unavailable" in result:
        ...     print("Plot generation failed")

        >>> # In parallel execution system
        >>> with ThreadPoolExecutor() as executor:
        ...     future = executor.submit(safe_plot_execution, plot_func)
        ...     result = future.result(timeout=60)

    Integration with Parallel System:
        - Used by compute_plots_parallel() for all plot generation
        - Enables individual plot failures without system-wide crashes
        - Supports timeout protection at the wrapper level
        - Provides consistent error handling across all visualizations

    Logging Output:
        Success: "Plot function plot_name executed in 2.34s"
        Failure: "Error in plot function plot_name: connection timeout"

    Performance Considerations:
        - Minimal overhead when plots execute successfully
        - Fast fallback generation for failed plots
        - Detailed timing for performance optimization
        - Memory-efficient error handling

    Return Type Detection:
        Analyzes __annotations__ to determine expected return format:
        - str → single HTML fallback
        - tuple[str, str] → dual HTML fallbacks
        - tuple[str, str, pd.DataFrame] → dual HTML + empty DataFrame
        - Default → single HTML fallback

    Note:
        This function is the cornerstone of the application's error resilience.
        It ensures that the dashboard can start and operate even when some
        visualizations fail, providing users with maximum available content.
    """
    try:
        start_time = time.time()
        result = plot_func(*args, **kwargs)
        execution_time = time.time() - start_time

        logger.info(f"Plot function {plot_func.__name__} executed in {execution_time:.2f}s")
        return result

    except Exception as e:
        logger.error(f"Error in plot function {plot_func.__name__}: {str(e)}")

        # Return appropriate fallback based on expected return type
        if hasattr(plot_func, '__annotations__'):
            return_type = plot_func.__annotations__.get('return', str)
            if return_type == str:
                return create_fallback_plot(plot_func.__name__, str(e))
            elif 'tuple' in str(return_type):
                fallback = create_fallback_plot(plot_func.__name__, str(e))
                # Count expected tuple elements from annotation
                type_str = str(return_type)
                str_count = type_str.count('str')
                if str_count >= 3 and 'DataFrame' not in type_str:
                    return tuple([fallback] * str_count)
                elif 'DataFrame' in type_str:
                    return fallback, fallback, pd.DataFrame()
                else:
                    return fallback, fallback

        # Default fallback
        return create_fallback_plot(plot_func.__name__, str(e))

_version_registry = None


def get_version_registry():
    """The process-wide :class:`plots.versions.VersionRegistry` (#169)."""
    global _version_registry
    if _version_registry is None:
        from .versions import VersionRegistry
        _version_registry = VersionRegistry(run_sparql_query_with_retry)
    return _version_registry


def get_latest_version() -> str:
    """Get the latest AOP-Wiki RDF database version.

    Served from the memoized version registry (one typed query, ~0.65 s, cached
    for 10 minutes) instead of a full-triple scan per call (~11 s) (#169).

    Returns:
        str: Latest version string (e.g., "2026-10-01"), or "Unknown" if the
        endpoint has never answered.
    """
    return get_version_registry().latest() or "Unknown"


def get_all_versions() -> list[dict]:
    """Get all available AOP-Wiki RDF database versions, newest first.

    Served from the memoized version registry (#169). Only graphs that contain
    AOPs count as versions, and there is no upper limit on how many.

    Returns:
        list[dict]: List of version dictionaries with keys:
            - version: Version string (e.g., "2025-07-01")
            - graph_uri: Full graph URI (e.g., "http://aopwiki.org/graph/2025-07-01")
            - date: Human-readable date string

    Example:
        >>> versions = get_all_versions()
        >>> print(f"Latest: {versions[0]['version']}")
        Latest: 2026-10-01
    """
    from .versions import GRAPH_PREFIX
    return [
        {'version': v, 'graph_uri': f"{GRAPH_PREFIX}{v}", 'date': v}
        for v in get_version_registry().versions()
    ]


def get_version_range() -> Optional[dict]:
    """Count and first/last dates of the loaded versions, for page copy (#279).

    Returns ``{'count': 33, 'first': '2018-04-01', 'last': '2026-10-01'}``, or
    None when the registry holds no versions (endpoint never answered).
    """
    versions = sorted(get_version_registry().versions())
    if not versions:
        return None
    return {'count': len(versions), 'first': versions[0], 'last': versions[-1]}


def is_known_version(version) -> bool:
    """True only for a version the endpoint holds, per the memoized registry (#286).

    This is the one check every request-supplied version goes through (see
    ``_validate_version_args`` in app.py) before it can reach a SPARQL query, a
    cache key or a download filename. The format check comes first so a crafted
    value never costs a registry lookup.
    """
    from .versions import is_version_string
    return is_version_string(version) and version in get_version_registry().versions()


# --- Snapshot plot cache keys (#166) ----------------------------------------
# Snapshot ("latest_*") plots used to cache under a bare name such as
# 'latest_entity_counts', which every ?version= render overwrote, so a download
# could return a different version than the one its filename named. They are now
# cached only as '<plot>_<YYYY-MM-DD>', with the version resolved before anything
# is computed, and every reader resolves the same way.

_VERSIONED_KEY_RE = re.compile(r'_(\d{4}-\d{2}-\d{2}|latest)$')


def resolve_version(version: Optional[str] = None) -> Optional[str]:
    """The concrete version a request refers to: ``version``, else the latest.

    Returns None only when no version is known (endpoint never answered).
    """
    if version:
        return version
    latest = get_latest_version()
    return None if latest == "Unknown" else latest


def plot_cache_key(plot_name: str, version: Optional[str] = None) -> str:
    """Cache key for ``plot_name`` at ``version`` (default: the latest).

    Only snapshot plots (``latest_*``) are per version; trend plots and keys
    that already end in a version are returned unchanged.
    """
    if not plot_name.startswith('latest_') or _VERSIONED_KEY_RE.search(plot_name):
        return plot_name
    return f"{plot_name}_{resolve_version(version) or 'latest'}"


def resolves_version(func):
    """Decorator for snapshot plot functions: ``version=None`` becomes the latest.

    The plot then queries one explicit graph and caches under that date, so the
    "latest" render and an explicit render of the same version share a key.
    """
    @functools.wraps(func)
    def wrapper(version: Optional[str] = None, *args, **kwargs):
        return func(resolve_version(version), *args, **kwargs)
    return wrapper


# SPARQL class URIs for the four headline entity types tracked across versions
# (also used by the entity birth/death helper below).
ENTITY_TYPE_CLASSES: Dict[str, str] = {
    "AOPs": "aopo:AdverseOutcomePathway",
    "KEs": "aopo:KeyEvent",
    "KERs": "aopo:KeyEventRelationship",
    "Stressors": "nci:C54571",
}


def fetch_entity_uris_in_graph(graph_uri: str, entity_class: str) -> set:
    """Fetch the set of entity URIs of a given class in a single named graph.

    Args:
        graph_uri: Full graph URI (e.g. "http://aopwiki.org/graph/2025-07-01").
        entity_class: Prefixed SPARQL class name (e.g. "aopo:KeyEvent",
            "nci:C54571"). The endpoint must have the corresponding prefix
            bound — Virtuoso's AOP-Wiki deployment has aopo/nci preconfigured.

    Returns:
        set[str]: Set of distinct entity URIs in the graph.
    """
    query = f"""
        SELECT DISTINCT ?e
        WHERE {{
            GRAPH <{graph_uri}> {{ ?e a {entity_class} . }}
        }}
    """
    try:
        results = run_sparql_query_with_retry(query)
        return {r.get('e', {}).get('value', '') for r in results if r.get('e', {}).get('value')}
    except Exception as e:
        logger.error(f"Error fetching entities of class {entity_class} in {graph_uri}: {e}")
        # A failed query must fail the whole plot, not leave a partial one to be cached (#167).
        raise SparqlUnavailable(f"{type(e).__name__}: {e}") from e


def fetch_entity_uris_by_version(
    entity_type: str,
    versions: List[str],
    max_workers: int = 5,
) -> Dict[str, set]:
    """Fetch the entity URI set for one class across all given versions in parallel.

    Internal helper shared by `diff_entities_between_versions` (#71) and by
    the cumulative-removed view (#72). Centralised so both views run the
    same per-version fetch implementation.

    Args:
        entity_type: A key in `ENTITY_TYPE_CLASSES`.
        versions: List of YYYY-MM-DD version strings to fetch.
        max_workers: ThreadPool size for the parallel per-version queries.

    Returns:
        dict[version_str, set[str]]: Per-version sets of distinct entity URIs.
        Versions whose query fails resolve to an empty set (logged).
    """
    if entity_type not in ENTITY_TYPE_CLASSES:
        raise ValueError(
            f"Unknown entity_type {entity_type!r}; expected one of "
            f"{sorted(ENTITY_TYPE_CLASSES)}"
        )
    cache_key = (entity_type, tuple(sorted(set(versions))))
    cached = _entity_uris_cache.get(cache_key)
    if cached is not None:
        return {v: cached[v].copy() for v in versions if v in cached}

    entity_class = ENTITY_TYPE_CLASSES[entity_type]
    # Single bulk SPARQL — returns (?graph, ?e) for ALL versions at once and
    # group by graph in Python. Replaces the previous per-version fan-out
    # (33 small queries per entity type) with one round-trip; on the live
    # multi-endpoint that's ~50K rows for KERs, well under the 100K cap.
    bulk_query = f"""
        SELECT ?graph ?e WHERE {{
            GRAPH ?graph {{ ?e a {entity_class} . }}
            FILTER(STRSTARTS(STR(?graph), "http://aopwiki.org/graph/"))
        }}
    """
    uris_by_version: Dict[str, set] = {v: set() for v in versions}
    # No fallback to an empty result: that was cached for the process lifetime
    # and showed every entity as removed (#167). SparqlUnavailable propagates.
    results = run_sparql_query_with_retry(bulk_query)

    for r in results:
        graph_uri = r.get('graph', {}).get('value', '')
        e_uri = r.get('e', {}).get('value', '')
        if not graph_uri or not e_uri:
            continue
        v = graph_uri.rsplit('/', 1)[-1]
        if v in uris_by_version:
            uris_by_version[v].add(e_uri)

    _entity_uris_cache[cache_key] = uris_by_version
    return {v: uris_by_version[v].copy() for v in versions if v in uris_by_version}


# Module-level cache shared by diff_entities_between_versions (#71) and the
# cumulative-removed plot (#72). With the new bulk-query path above, the
# cache means the second plot incurs zero SPARQL traffic.
_entity_uris_cache: Dict[tuple, Dict[str, set]] = {}


def diff_entities_between_versions(
    entity_type: str,
    versions: Optional[List[str]] = None,
    max_workers: int = 5,
) -> pd.DataFrame:
    """Compute the per-version gross added/removed entity flow ("birth/death" curve).

    For each adjacent snapshot pair (v_prev → v_curr), counts entities that
    are present in v_curr but not v_prev (added) and present in v_prev but
    not v_curr (removed). A net delta of zero can hide significant churn —
    this helper exposes it. Used by `plot_entity_birth_death` (#71) and
    reusable by other PRs that need version-to-version set differences
    (#66 KE migration map, #70 curator view, #72 cumulative removals).

    Args:
        entity_type: One of the keys in `ENTITY_TYPE_CLASSES`
            ("AOPs", "KEs", "KERs", "Stressors").
        versions: Optional pre-sorted list of YYYY-MM-DD version strings.
            If omitted, queried via `get_all_versions()`.
        max_workers: ThreadPool size for the per-version fetch queries.

    Returns:
        pd.DataFrame with one row per transition (indexed by v_curr) and
        columns:
            - version (str): v_curr (the newer of the pair).
            - prev_version (str): v_prev.
            - entity_type (str): the input entity_type.
            - added_count (int)
            - removed_count (int)
            - stable_count (int)
            - added_uris (str): semicolon-joined list of added URIs.
            - removed_uris (str): semicolon-joined list of removed URIs.
        The earliest version has no v_prev and is therefore omitted from
        the result.
    """
    if versions is None:
        versions = [v['version'] for v in get_all_versions()]
    # Chronological order (YYYY-MM-DD sorts lexicographically).
    versions = sorted(set(versions))

    if len(versions) < 2:
        return pd.DataFrame(columns=[
            'version', 'prev_version', 'entity_type',
            'added_count', 'removed_count', 'stable_count',
            'added_uris', 'removed_uris',
        ])

    uris_by_version = fetch_entity_uris_by_version(entity_type, versions, max_workers=max_workers)

    rows = []
    for prev, curr in zip(versions, versions[1:]):
        prev_set = uris_by_version.get(prev, set())
        curr_set = uris_by_version.get(curr, set())
        added = curr_set - prev_set
        removed = prev_set - curr_set
        stable = prev_set & curr_set
        rows.append({
            'version': curr,
            'prev_version': prev,
            'entity_type': entity_type,
            'added_count': len(added),
            'removed_count': len(removed),
            'stable_count': len(stable),
            'added_uris': ';'.join(sorted(added)),
            'removed_uris': ';'.join(sorted(removed)),
        })

    return pd.DataFrame(rows)


def build_export_filename(plot_name: str, format: str, version: str = None) -> str:
    """Build self-documenting export filename with date and optional version.

    For trend plots (multi-version): includes export date only.
    For latest plots (single version): includes both version and export date.

    Args:
        plot_name: Name of the plot (underscores will be converted to hyphens)
        format: File format extension (csv, png, svg)
        version: Optional version string for latest-data exports

    Returns:
        str: Filename like 'aop-entity-counts_2026-02-21_v2025-12-01.csv'

    Examples:
        >>> build_export_filename('latest_entity_counts', 'csv', '2025-12-01')
        'latest-entity-counts_2026-02-21_v2025-12-01.csv'
        >>> build_export_filename('ke_components_absolute', 'png')
        'ke-components-absolute_2026-02-21.png'
    """
    from datetime import datetime
    date_str = datetime.now().strftime('%Y-%m-%d')
    if plot_name.startswith('latest_'):
        # Name the version that is actually exported, also when none was asked for (#166).
        version = resolve_version(version)
    clean_name = plot_name.replace('_', '-')

    if version:
        return f"{clean_name}_{date_str}_v{version}.{format}"
    return f"{clean_name}_{date_str}.{format}"


# One Chromium per worker for image exports (#267). Kaleido's sync server hands
# results back on a single queue, so concurrent calls could swap images: the lock
# serialises them. Started lazily, after gunicorn forks the worker. Its renderer
# grows with every figure (600-800 MB after ~100), so it is restarted after
# KALEIDO_RECYCLE_AFTER exports and stopped after KALEIDO_IDLE_SECONDS without one.
KALEIDO_RECYCLE_AFTER = 25
KALEIDO_IDLE_SECONDS = 120
_kaleido_lock = threading.Lock()
_kaleido_pid = None
_kaleido_exports = 0
_kaleido_idle_timer = None


def _stop_kaleido():
    """Stop this worker's Chromium. The caller holds ``_kaleido_lock``."""
    global _kaleido_pid, _kaleido_exports
    if _kaleido_pid == os.getpid():
        try:
            import kaleido
            kaleido.stop_sync_server(silence_warnings=True)
        except Exception as e:
            logger.warning(f"Kaleido server not stopped: {e}")
    _kaleido_pid = None
    _kaleido_exports = 0


def _stop_kaleido_when_idle():
    with _kaleido_lock:
        _stop_kaleido()


def _to_image(fig, **kwargs) -> bytes:
    global _kaleido_pid, _kaleido_exports, _kaleido_idle_timer
    with _kaleido_lock:
        if _kaleido_idle_timer is not None:
            _kaleido_idle_timer.cancel()
            _kaleido_idle_timer = None
        if _kaleido_pid != os.getpid():
            try:
                import kaleido
                # No MathJax: no figure uses LaTeX, and it would be fetched from a CDN.
                kaleido.start_sync_server(silence_warnings=True, mathjax=False)
            except Exception as e:  # falls back to one Chromium per export
                logger.warning(f"Kaleido server not started: {e}")
            _kaleido_pid = os.getpid()
            _kaleido_exports = 0
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="The kopts argument is ignored")
                image = pio.to_image(fig, **kwargs)
        except Exception:
            # A crashed Chromium would fail every later export: start afresh next time.
            _stop_kaleido()
            raise
        _kaleido_exports += 1
        if _kaleido_exports >= KALEIDO_RECYCLE_AFTER:
            _stop_kaleido()
        else:
            _kaleido_idle_timer = threading.Timer(KALEIDO_IDLE_SECONDS, _stop_kaleido_when_idle)
            _kaleido_idle_timer.daemon = True
            _kaleido_idle_timer.start()
        return image


def export_figure_as_image(
    plot_name: str,
    format: str = 'png',
    width: Optional[int] = None,
    height: Optional[int] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    version: Optional[str] = None,
) -> Optional[bytes]:
    """Export a cached Plotly figure as PNG or SVG image.

    Args:
        plot_name: Name of the plot in _plot_figure_cache
        format: Image format ('png' or 'svg')
        width: Image width in pixels. None (default) renders at the figure's own
            layout width so the export matches the plot as designed rather than a
            hard-coded size.
        height: Image height in pixels. None (default) renders at the figure's own
            layout height — important for the tall, dynamic-height plots that a
            fixed height would otherwise squash.
        start: Optional YYYY-MM-DD lower bound for the snapshot range (#44).
            Applied as an x-axis clamp on snapshot-keyed trend plots.
        end: Optional YYYY-MM-DD upper bound for the snapshot range (#44).
        version: Snapshot version for a ``latest_*`` plot (default: the latest);
            ignored for trend plots (#166).

    Returns:
        bytes: Image data as bytes, or None if export fails

    Example:
        >>> image_bytes = export_figure_as_image('latest_entity_counts', 'png')
        >>> if image_bytes:
        ...     with open('plot.png', 'wb') as f:
        ...         f.write(image_bytes)
    """
    plot_name = plot_cache_key(plot_name, version)
    try:
        if plot_name not in _plot_figure_cache:
            # May simply be a plot this worker never rendered — recompute once.
            if not _rewarm_cache_key(_plot_figure_cache, plot_name):
                logger.error(f"Plot {plot_name} not found in figure cache")
                return None

        fig = _plot_figure_cache[plot_name]

        # If a date-range is requested, clamp the x-axis to the matching window.
        if start or end:
            try:
                fig = _clamp_figure_to_range(fig, start, end)
            except Exception as e:  # never let a clamp failure break the export
                logger.warning(f"Could not apply date-range clamp to {plot_name}: {e}")

        image_bytes = _to_image(fig, format=format, width=width, height=height)

        logger.info(f"Successfully exported {plot_name} as {format.upper()}")
        return image_bytes

    except Exception as e:
        logger.error(f"Error exporting {plot_name} as {format}: {e}")
        return None


def apply_snapshot_xaxis(fig, title: str = "Snapshot date"):
    """Format the quarterly-snapshot x-axis of a trend figure.

    Trend plots feed YYYY-MM-DD **strings** to Plotly, which auto-detects a
    date axis and thins the tick labels to fit — one per year or two at the
    ~500px card widths used on /trends.

    Two things break that and should not be reintroduced:

    * ``tickmode='array'`` with every snapshot as an explicit tickval. All 33
      dates then render at -45° inside the card and collapse into an illegible
      smear (#127). Let Plotly choose the ticks instead.
    * Converting the x values to datetimes. ``_figure_x_categories`` only
      collects ``str`` x-values, so the /trends date-range selector would
      silently stop clamping the figure (see ``_clamp_figure_to_range``).

    Args:
        fig: Plotly figure whose x-axis carries YYYY-MM-DD strings.
        title: Axis title. Defaults to the reader-facing "Snapshot date"
            rather than the raw ``version`` column name.
    """
    fig.update_xaxes(title_text=title, tickangle=0)
    return fig


def pad_axis_for_outside_labels(fig, axis: str = "x", frac: float = 0.15):
    """Give bar value-labels drawn ``textposition='outside'`` room so the top
    bar's number isn't clipped at the plot/canvas edge (#plot-review).

    Plotly draws outside text past the axis end and then clips it at the axis
    line, so the single longest bar routinely loses its last digit while every
    shorter bar renders fine. This extends the value axis range by ``frac`` and
    sets ``cliponaxis=False`` so labels may spill into the (already present)
    margin instead of being cut.

    Args:
        fig: the figure to adjust in place.
        axis: value axis carrying the bar magnitudes — ``"x"`` for horizontal
            bars, ``"y"`` for vertical bars.
        frac: fraction of the data span to add as head-room (default 15%).
    """
    import numbers
    vals = []
    for tr in fig.data:
        arr = getattr(tr, axis, None)
        if arr is None:
            continue
        # numbers.Real (not bare int/float) so numpy.int64/float64 scalars —
        # which pandas hands back — are counted rather than silently skipped.
        vals += [v for v in arr if isinstance(v, numbers.Real) and not isinstance(v, bool)]
    if not vals:
        return fig
    lo = min(0, min(vals))
    hi = max(vals)
    pad = (hi - lo or 1) * frac
    if axis == "x":
        fig.update_xaxes(range=[lo, hi + pad])
    else:
        fig.update_yaxes(range=[lo, hi + pad])
    fig.update_traces(cliponaxis=False)
    return fig


def humanize_predicate_uri(uri: str) -> str:
    """Turn an unmapped predicate URI into a readable label as a last resort.

    The property-presence charts label each series from property_labels.csv.
    When a predicate is missing from that file the old code fell back to the
    raw URI, so e.g. 'http://purl.org/dc/terms/license' showed up verbatim as a
    legend entry among human labels (#130). This gives a graceful fallback —
    'License' — for any predicate that slips through, so a future gap degrades
    to an imperfect label rather than a URL. The real fix for a known predicate
    is still to add a curated row to property_labels.csv (correct label + type).
    """
    if not isinstance(uri, str) or not uri:
        return uri
    tail = uri.rsplit("#", 1)[-1].rsplit("/", 1)[-1]
    tail = tail.replace("_", " ").replace("-", " ").strip()
    return tail.title() if tail else uri


def mask_property_prefix_zeros(df, value_cols=("count", "percentage")):
    """Blank each property's run of leading zeros before it first appears.

    Property-presence data is reindexed to a complete (version × property) grid,
    so a property absent from early snapshots is filled with 0. Drawn as a line,
    that reads as a value sitting at zero and then jumping — instant adoption —
    when really the property did not exist in the data yet (#130). Masking the
    leading zeros to NaN (with connectgaps off) makes each series start at its
    first real point. Interior zeros — a property that genuinely dropped back to
    none mid-history — are left intact.

    Operates on a copy; the input frame (used for the CSV/raw-data export, where
    0 is the truthful value) is not modified.
    """
    df = df.sort_values(["property", "version"]).reset_index(drop=True).copy()
    for _prop, g in df.groupby("property", sort=False):
        counts = g["count"].values
        nz = counts > 0
        if not nz.any():
            continue
        first = int(nz.argmax())  # positional index of first non-zero
        if first > 0:
            rows = g.index[:first]
            for c in value_cols:
                if c in df.columns:
                    df.loc[rows, c] = float("nan")
    return df


# Enough distinct marker glyphs that, paired with the colour palette, every
# series in a property-presence chart is uniquely identified: the palette has
# 11 colours and this has 13 symbols, so the (colour, symbol) pair only repeats
# after lcm(11,13)=143 series — far more than any entity's property count.
_MARKER_SYMBOLS = [
    'circle', 'square', 'diamond', 'triangle-up', 'cross', 'x', 'star',
    'pentagon', 'hexagon', 'octagon', 'triangle-down', 'triangle-left',
    'triangle-right',
]


def build_property_presence_figure(df, y_col, y_title, entity_label, percentage=False):
    """Single property-presence line chart, one series per property.

    Every property is a line distinguished by BOTH colour and marker shape, so
    the ~17 series stay tellable apart even where the 11-colour palette repeats
    (#130). The legend sits below the plot and wraps, so no series is hidden
    behind a scrollbar the way the old in-plot legend was.

    Series are ordered by property type (Essential → … → Metadata) then label,
    so related properties group in the legend. `df` is expected to carry
    `version`, `display_label`, the `y_col`, and optionally `type`. Callers pass
    a frame whose leading zeros are already masked (see
    mask_property_prefix_zeros) so lines start when a property first appears.
    """
    props = list(df["display_label"].drop_duplicates())
    if not props:
        return create_fallback_plot(
            f"{entity_label} Property Presence", "No properties to display"
        )

    if "type" in df.columns:
        order_df = df[["display_label", "type"]].drop_duplicates()
        type_rank = {t: i for i, t in enumerate(PROPERTY_TYPE_ORDER)}
        order_df = order_df.assign(
            _k=order_df["type"].map(lambda t: type_rank.get(t, len(type_rank)))
        )
        ordered = order_df.sort_values(["_k", "display_label"])["display_label"].tolist()
    else:
        ordered = sorted(props)

    fig = px.line(
        df,
        x="version",
        y=y_col,
        color="display_label",
        markers=True,
        category_orders={"display_label": ordered},
        color_discrete_sequence=BRAND_COLORS['palette'],
        labels={y_col: y_title, "display_label": "Property"},
    )
    # Single panel, but every series carries BOTH a brand-palette colour and its
    # own marker SHAPE, so the ~17-26 properties stay tellable apart where the
    # 11-colour brand palette repeats — shape differentiation is the deliberate
    # alternative to adding non-brand colours or splitting into facets.
    for i, trace in enumerate(fig.data):
        trace.update(
            marker=dict(symbol=_MARKER_SYMBOLS[i % len(_MARKER_SYMBOLS)], size=7),
            line=dict(width=1.5),
            connectgaps=False,
        )

    apply_snapshot_xaxis(fig)
    fig.update_yaxes(title_text=y_title)
    if percentage:
        fig.update_yaxes(range=[0, 105])

    fig.update_layout(
        # Horizontal legend below the plot: it wraps to as many rows as needed,
        # so all series stay visible instead of scrolling inside the plot.
        legend=dict(
            orientation="h",
            yanchor="top", y=-0.25,
            xanchor="left", x=0,
            font=dict(size=10),
            title_text="",
        ),
        margin=dict(l=55, r=20, t=40, b=140),
        height=560,
    )
    return fig


def _clamp_figure_to_range(fig, start: Optional[str], end: Optional[str]):
    """Return a deep-copied figure with its x-axis clamped to [start, end].

    Trend plots render YYYY-MM-DD strings on the x-axis, which Plotly
    auto-detects as ``type='date'``. The clamp range must therefore be
    expressed in the SAME units — ISO date strings (±12h padded so boundary
    markers don't clip). Passing ordinal indices to a date axis makes Plotly
    reinterpret them as milliseconds-since-epoch and the window collapses to
    1970 (the bug fixed in #44; regression-guarded by #61). Only when the
    bounds are not YYYY-MM-DD do we fall back to ordinal index positions.

    The input figure is never mutated; a deep copy is returned.
    """
    import copy
    from datetime import datetime, timedelta

    fig = copy.deepcopy(fig)
    versions = _figure_x_categories(fig)
    if not versions:
        return fig

    s_str = start if start else versions[0]
    e_str = end if end else versions[-1]
    try:
        s_dt = datetime.strptime(s_str, '%Y-%m-%d') - timedelta(hours=12)
        e_dt = datetime.strptime(e_str, '%Y-%m-%d') + timedelta(hours=12)
        fig.update_xaxes(range=[s_dt.isoformat(), e_dt.isoformat()], autorange=False)
    except ValueError:
        # Not a YYYY-MM-DD axis — fall back to ordinal positions.
        s_idx = _index_at_or_after(versions, start) if start else 0
        e_idx = _index_at_or_before(versions, end) if end else len(versions) - 1
        if s_idx is not None and e_idx is not None and s_idx <= e_idx:
            fig.update_xaxes(range=[s_idx - 0.5, e_idx + 0.5], autorange=False)
    return fig


def _figure_x_categories(fig) -> list:
    """Collect the sorted union of x-values across all traces of a figure.

    Trend plots have a categorical x-axis whose values are YYYY-MM-DD strings.
    Different traces (e.g. one per Entity) may have different per-trace x
    lists; the union — sorted lexicographically (which equals chronological
    for YYYY-MM-DD) — gives a stable index space.
    """
    seen = set()
    for tr in getattr(fig, 'data', []) or []:
        xs = getattr(tr, 'x', None)
        # plotly>=6 stores numeric arrays as a typed-array spec ({'bdata', 'dtype'}),
        # e.g. after a deepcopy; its keys are not categories.
        if xs is None or isinstance(xs, dict):
            continue
        for x in xs:
            if isinstance(x, str):
                seen.add(x)
    return sorted(seen)


def _index_at_or_after(versions: list, target: str) -> Optional[int]:
    for i, v in enumerate(versions):
        if v >= target:
            return i
    return None


def _index_at_or_before(versions: list, target: str) -> Optional[int]:
    last = None
    for i, v in enumerate(versions):
        if v <= target:
            last = i
    return last


def export_graph_uri(cache_key: str) -> Optional[str]:
    """Named graph a snapshot cache key such as ``latest_x_2026-10-01`` was
    computed from, or None for trend plots (#280)."""
    from .versions import GRAPH_PREFIX
    match = _VERSIONED_KEY_RE.search(cache_key)
    if cache_key.startswith('latest_') and match and match.group(1) != 'latest':
        return f"{GRAPH_PREFIX}{match.group(1)}"
    return None


def get_csv_with_metadata(
    plot_name: str,
    include_metadata: bool = True,
    start: Optional[str] = None,
    end: Optional[str] = None,
    version: Optional[str] = None,
) -> Optional[str]:
    """Generate CSV string with optional metadata headers.

    Args:
        plot_name: Name of the plot in _plot_data_cache
        include_metadata: Whether to include metadata header rows
        start: Optional YYYY-MM-DD lower bound (inclusive) on the snapshot
            version column (#44). Rows are filtered against a `version` or
            `Version` column; plots without one are returned unfiltered.
        end: Optional YYYY-MM-DD upper bound (inclusive).
        version: Snapshot version for a ``latest_*`` plot (default: the latest);
            ignored for trend plots (#166).

    Returns:
        str: CSV string with optional metadata, or None if data not found

    Example:
        >>> csv_data = get_csv_with_metadata('latest_entity_counts')
        >>> print(csv_data[:100])
        # Export Date: 2025-10-02 14:30:00
        # Plot: latest_entity_counts
        ...
    """
    plot_name = plot_cache_key(plot_name, version)
    try:
        if plot_name not in _plot_data_cache:
            # May simply be a plot this worker never rendered — recompute once.
            if not _rewarm_cache_key(_plot_data_cache, plot_name):
                logger.error(f"Plot {plot_name} not found in data cache")
                return None

        df = _plot_data_cache[plot_name]

        # Apply optional snapshot-range filter (#44). YYYY-MM-DD strings sort
        # lexicographically the same as chronologically, so a direct string
        # comparison is correct.
        version_col = 'version' if 'version' in df.columns else ('Version' if 'Version' in df.columns else None)
        if version_col and (start or end):
            mask = pd.Series(True, index=df.index)
            if start:
                mask &= df[version_col].astype(str) >= start
            if end:
                mask &= df[version_col].astype(str) <= end
            df = df[mask]

        if include_metadata:
            from datetime import datetime
            metadata_lines = [
                f"# AOP-Wiki RDF Dashboard Export",
                f"# Export Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                f"# Plot: {plot_name}",
                f"# Data Source: {Config.SPARQL_PUBLIC_ENDPOINT}",
                f"# Rows: {len(df)}",
                f"#"
            ]
            # Snapshot exports name the dated graph they were computed from (#280).
            graph_uri = export_graph_uri(plot_name)
            if graph_uri:
                metadata_lines.insert(4, f"# Graph: {graph_uri}")
            if start or end:
                metadata_lines.insert(
                    4,
                    f"# Snapshot range: {start or '(unbounded)'} → {end or '(unbounded)'}"
                )

            # Add version if available in DataFrame
            if 'Version' in df.columns and not df.empty:
                version = df['Version'].iloc[0]
                metadata_lines.insert(3, f"# Database Version: {version}")

            metadata_header = '\n'.join(metadata_lines) + '\n'
            return metadata_header + df.to_csv(index=False)
        else:
            return df.to_csv(index=False)

    except Exception as e:
        logger.error(f"Error generating CSV for {plot_name}: {e}")
        return None


def create_bulk_download(
    plot_names: list,
    formats: list = ['csv', 'png', 'svg'],
    start: Optional[str] = None,
    end: Optional[str] = None,
    version: Optional[str] = None,
) -> Optional[bytes]:
    """Create a ZIP archive containing multiple plots in multiple formats.

    Args:
        plot_names: List of plot names to include in the ZIP
        formats: List of formats to export ('csv', 'png', 'svg')
        start: Optional YYYY-MM-DD lower bound forwarded to each export (#44).
        end: Optional YYYY-MM-DD upper bound forwarded to each export.
        version: Snapshot version for the ``latest_*`` plots (default: latest).

    Returns:
        bytes: ZIP file contents as bytes, or None if creation fails

    Example:
        >>> zip_bytes = create_bulk_download(['latest_entity_counts', 'latest_ke_components'])
        >>> if zip_bytes:
        ...     with open('plots.zip', 'wb') as f:
        ...         f.write(zip_bytes)
    """
    import io
    import zipfile

    try:
        # Create an in-memory ZIP file
        zip_buffer = io.BytesIO()

        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            for plot_name in plot_names:
                # Add CSV if requested
                if 'csv' in formats:
                    csv_data = get_csv_with_metadata(plot_name, include_metadata=True, start=start, end=end, version=version)
                    if csv_data:
                        zip_file.writestr(f'{plot_name}.csv', csv_data)
                        logger.info(f"Added {plot_name}.csv to ZIP")

                # Add PNG if requested
                if 'png' in formats:
                    png_bytes = export_figure_as_image(plot_name, 'png', start=start, end=end, version=version)
                    if png_bytes:
                        zip_file.writestr(f'{plot_name}.png', png_bytes)
                        logger.info(f"Added {plot_name}.png to ZIP")

                # Add SVG if requested
                if 'svg' in formats:
                    svg_bytes = export_figure_as_image(plot_name, 'svg', start=start, end=end, version=version)
                    if svg_bytes:
                        zip_file.writestr(f'{plot_name}.svg', svg_bytes)
                        logger.info(f"Added {plot_name}.svg to ZIP")

        # Get the ZIP file contents
        zip_buffer.seek(0)
        zip_bytes = zip_buffer.read()

        logger.info(f"Successfully created ZIP with {len(plot_names)} plots in {len(formats)} formats")
        return zip_bytes

    except Exception as e:
        logger.error(f"Error creating bulk download ZIP: {e}")
        return None
