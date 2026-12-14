AOP-Wiki RDF Dashboard Documentation
=====================================

The AOP-Wiki RDF Dashboard is a Flask application with interactive visualizations of how
Adverse Outcome Pathway (AOP) data has changed over time.

The dashboard gets its data through SPARQL, draws its charts in the official house style,
and has a CSV export for every chart.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   modules
   quickstart
   configuration
   api

Features
--------

* Web interface with tabbed navigation
* Time-series visualizations of how the data changed
* Snapshots of the current state, with entity counts
* SPARQL queries with retry logic
* CSV download of the data behind every visualization
* Parallel plot generation and caching
* Fallback visualizations when a plot fails

Quick start
-----------

1. Install dependencies:

   .. code-block:: bash

      pip install -r requirements.txt

2. Configure SPARQL endpoint:

   .. code-block:: bash

      export SPARQL_ENDPOINT=http://localhost:8890/sparql

3. Run the application:

   .. code-block:: bash

      python app.py

4. Open http://localhost:5000 in your browser

Architecture overview
--------------------

The application has three main components:

**app.py**
    Flask application with parallel plot computation and CSV download endpoints

**plots.py** 
    Visualization library with SPARQL queries and data processing

**config.py**
    Centralized configuration management with validation and environment variables

Visualization categories
-----------------------

**Historical Trends**
    * Entity evolution over time (AOPs, KEs, KERs, Stressors)
    * Network density analysis
    * Author contribution patterns
    * Component annotation trends

**Latest Data Analysis**
    * Current entity counts and distribution
    * Data completeness assessment
    * Ontology usage analysis
    * Network connectivity metrics

**Specialized Analysis**
    * AOP lifecycle analysis
    * Property presence trends
    * Biological process/object ontology usage
    * Key Event annotation depth

Performance features
-------------------

* Plots are generated in parallel with ThreadPoolExecutor
* Plot data is cached, so CSV exports need no recomputation
* A failing plot does not affect the rest of the system
* Real-time endpoint status and performance tracking

Brand integration
----------------

All visualizations use the official house style color palette:

**Primary Colors:**

* Primary Dark: #29235C (Main brand color)
* Primary Magenta: #E6007E (Accent color)  
* Primary Blue: #307BBF (Supporting blue)

**Secondary Colors:**

* Light Blue: #009FE3
* Orange: #EB5B25 (Content highlight)
* Sky Blue: #93D5F6 (Light accent)
* Deep Magenta: #9A1C57
* Teal: #45A6B2
* Purple: #B81178
* Dark Teal: #005A6C
* Violet: #64358C

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`