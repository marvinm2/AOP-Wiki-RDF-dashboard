Configuration guide
==================

The AOP-Wiki RDF Dashboard is configured with environment variables. Each variable has
a default.

Environment variables
---------------------

SPARQL configuration
~~~~~~~~~~~~~~~~~~~

**SPARQL_ENDPOINT**
   * **Default**: ``http://localhost:8890/sparql``
   * **Description**: URL of the SPARQL endpoint containing AOP-Wiki RDF data
   * **Example**: ``export SPARQL_ENDPOINT=http://aopwiki.example.com:8890/sparql``

**SPARQL_TIMEOUT**
   * **Default**: ``30``
   * **Description**: Query timeout in seconds
   * **Range**: 1-300 seconds
   * **Example**: ``export SPARQL_TIMEOUT=60``

**SPARQL_MAX_RETRIES**
   * **Default**: ``3``
   * **Description**: Maximum retry attempts for failed queries
   * **Range**: 1-10 retries
   * **Example**: ``export SPARQL_MAX_RETRIES=5``

**SPARQL_RETRY_DELAY**
   * **Default**: ``2``
   * **Description**: Base delay between retries in seconds (uses exponential backoff)
   * **Range**: 1-10 seconds
   * **Example**: ``export SPARQL_RETRY_DELAY=3``

Flask web server
~~~~~~~~~~~~~~~

**FLASK_HOST**
   * **Default**: ``0.0.0.0``
   * **Description**: Host address for Flask server binding
   * **Options**: ``0.0.0.0`` (all interfaces), ``127.0.0.1`` (localhost only)
   * **Example**: ``export FLASK_HOST=127.0.0.1``

**FLASK_PORT**
   * **Default**: ``5000``
   * **Description**: Port number for Flask web server
   * **Range**: 1-65535
   * **Example**: ``export FLASK_PORT=8080``

**FLASK_DEBUG**
   * **Default**: ``False``
   * **Description**: Enable Flask debug mode (development only)
   * **Values**: ``true``, ``false``
   * **Example**: ``export FLASK_DEBUG=true``

Performance tuning
~~~~~~~~~~~~~~~~~~

**PARALLEL_WORKERS**
   * **Default**: ``5``
   * **Description**: Number of parallel workers for plot generation
   * **Range**: 1-20 (adjust based on CPU cores and memory)
   * **Example**: ``export PARALLEL_WORKERS=8``

**STARTUP_BUDGET**
   * **Default**: ``400``
   * **Description**: Total seconds startup may take: the wait for the endpoint to
     serve data plus the plot precompute. The precompute gets what the wait leaves
     (at least ``STARTUP_MIN_PRECOMPUTE``, default ``90``); plots still running
     at that point are recomputed on demand. Keep it below the swarm
     healthcheck ``start_period`` (420s).
   * **Example**: ``export STARTUP_BUDGET=400``

Logging and monitoring
~~~~~~~~~~~~~~~~~~~~~

**LOG_LEVEL**
   * **Default**: ``INFO``
   * **Description**: Logging verbosity level
   * **Values**: ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``, ``CRITICAL``
   * **Example**: ``export LOG_LEVEL=DEBUG``

**ENABLE_HEALTH_CHECK**
   * **Default**: ``True``
   * **Description**: Enable health check endpoints (/health, /status)
   * **Values**: ``true``, ``false``
   * **Example**: ``export ENABLE_HEALTH_CHECK=false``

**ENABLE_PERFORMANCE_LOGGING**
   * **Default**: ``True``
   * **Description**: Enable detailed performance logging
   * **Values**: ``true``, ``false``
   * **Example**: ``export ENABLE_PERFORMANCE_LOGGING=false``

Configuration validation
------------------------

At startup the application validates the configuration:

* SPARQL endpoint URLs are checked for a valid format
* Numeric values are checked against their allowed ranges
* Boolean values are converted from strings
* Related parameters are checked for consistency with each other

If validation fails, the application logs warnings and uses default values.

Deployment examples
------------------

Development setup
~~~~~~~~~~~~~~~~

.. code-block:: bash

   # Minimal development setup
   export SPARQL_ENDPOINT=http://localhost:8890/sparql
   export FLASK_DEBUG=true
   export LOG_LEVEL=DEBUG
   python app.py

Production setup
~~~~~~~~~~~~~~~

.. code-block:: bash

   # Production environment
   export SPARQL_ENDPOINT=http://prod-endpoint:8890/sparql
   export FLASK_HOST=0.0.0.0
   export FLASK_PORT=5000
   export LOG_LEVEL=INFO
   export PARALLEL_WORKERS=10
   export SPARQL_TIMEOUT=60
   gunicorn --bind 0.0.0.0:5000 --workers 4 app:app

Docker environment
~~~~~~~~~~~~~~~~~

.. code-block:: bash

   docker run -p 5000:5000 \
     -e SPARQL_ENDPOINT=http://endpoint:8890/sparql \
     -e PARALLEL_WORKERS=8 \
     -e SPARQL_TIMEOUT=90 \
     -e LOG_LEVEL=INFO \
     aop-dashboard

Configuration best practices
----------------------------

**Security**
   * Use ``FLASK_HOST=127.0.0.1`` for development or private networks
   * Disable debug mode in production (``FLASK_DEBUG=false``)
   * Use reverse proxy (nginx) for production deployments

**Performance**
   * Set ``PARALLEL_WORKERS`` to match available CPU cores
   * Increase timeouts for large datasets or slow networks
   * Use ``LOG_LEVEL=WARNING`` in production for better performance

**Reliability**
   * Increase ``SPARQL_MAX_RETRIES`` for unstable network connections
   * Set appropriate ``SPARQL_TIMEOUT`` based on dataset size
   * Enable health checks for monitoring (default: enabled)

**Monitoring**
   * Keep ``ENABLE_PERFORMANCE_LOGGING=true`` for performance insights
   * Use ``LOG_LEVEL=INFO`` for balanced logging in production
   * Monitor health endpoints for automated monitoring systems

Troubleshooting configuration
-----------------------------

**Application won't start:**
   * Check SPARQL_ENDPOINT URL format
   * Verify FLASK_PORT is not in use
   * Check file permissions and Python path

**Slow performance:**
   * Increase PARALLEL_WORKERS (if CPU allows)
   * Increase SPARQL_TIMEOUT for large queries
   * Check network latency to SPARQL endpoint

**Connection issues:**
   * Verify SPARQL endpoint accessibility
   * Increase SPARQL_MAX_RETRIES and SPARQL_RETRY_DELAY
   * Check firewall and network configuration