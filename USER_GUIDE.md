# AOP-Wiki Dashboard User Guide

This guide explains how to use the AOP-Wiki RDF Dashboard to analyze Adverse Outcome Pathways (AOPs) data.

## Getting started

### Accessing the dashboard
1. Open your web browser
2. Navigate to the dashboard URL (typically `http://localhost:5000`)
3. The dashboard loads automatically with the latest data

### System requirements
- A current version of Chrome, Firefox, Safari, or Edge
- An internet connection, which the interactive charts need
- A desktop screen of 1280px or wider works best; the dashboard also works on mobile

---

## Dashboard navigation

### Main tabs
The dashboard has two main sections, reached through the navigation tabs:

#### Latest Data tab
Shows the current state of the AOP-Wiki database, with real-time snapshots and quality metrics. Use it to see what the database holds now and to assess data quality.

#### Historical Trends tab
Shows how the database has changed over time, with time-series plots across versions. Use it for trend analysis, impact assessment, and tracking growth.

### Quick navigation buttons
Within each tab, use the section navigation buttons to jump to specific areas:
- **Database State** → Current entity counts and summaries
- **Network Analysis** → Connectivity and relationship analysis  
- **Data Quality** → Completeness and annotation patterns
- **KE Analysis** → Key Event component breakdowns

---

## Understanding the visualizations

### Latest Data visualizations

#### Entity counts
- Shows: Total AOPs, Key Events (KEs), Key Event Relationships (KERs), Stressors, and Authors
- Use case: Get a quick overview of database size and scope
- Interpretation: Higher counts indicate wider coverage

#### AOP connectivity
- Shows: Connected vs. Isolated AOPs based on shared Key Events
- Use case: Understand network structure and pathway relationships
- Interpretation: Higher connectivity suggests more integrated knowledge

#### KE component distribution
- Shows: Breakdown of Process, Object, and Action annotations
- Use case: Assess annotation completeness and patterns
- Interpretation: A balanced distribution indicates more complete annotation

#### AOP completeness
- Shows: Distribution of essential vs. optional property completeness
- Use case: Quality assessment of AOP documentation
- Interpretation: Higher completeness indicates better data quality

#### Biological usage patterns
- Shows: Distribution of ontology sources (GO, CHEBI, PR, etc.)
- Use case: Understand which biological domains are most represented
- Interpretation: Diversity indicates broad biological coverage

### Historical Trends visualizations

#### Entity count trends
- Shows: Growth of AOPs, KEs, KERs, and Stressors over time
- Use case: Track database growth and development patterns
- Toggle options: Absolute counts vs. delta (changes between versions)

#### Author contributions
- Shows: Number of unique authors contributing to AOPs over time
- Use case: Understand community growth and engagement
- Interpretation: Increasing authors indicates growing community involvement

#### AOP lifecycle analysis
- Shows: When AOPs were created vs. when they were last modified
- Use case: Understand content development and maintenance patterns
- Interpretation: Active modification suggests ongoing curation

---

## Data export

### CSV downloads
Every visualization has a "Download CSV" button that exports the data behind it.

#### How to download data
1. Find "Download CSV" in the top-right corner of the plot.
2. Click it; the browser downloads the CSV file.
3. Files are named automatically (e.g., `latest_entity_counts.csv`).

#### What a download contains
- All data points used to create the visualization
- The database version (date)
- Metadata such as totals, calculations, and reference values

The files can be opened in Excel, R, Python, or other tools.

#### Trend downloads
Historical trend plots offer "CSV (Abs)" for absolute values and "CSV (Δ)" for the changes between versions. All exports include the metadata needed to interpret them.

### Uses for exported data
The CSV files can be imported into statistical software or spreadsheets, used for custom reports on subsets of the data, used in other applications or workflows, or kept as snapshots for later reference.

---

## Interactive features

### Plot interactions
- Hover over a data point to see its values.
- Zoom with the mouse wheel or the plot controls.
- Click and drag to pan a zoomed plot.
- Double-click to reset the zoom.

### View toggles
- Historical trends can show absolute values or deltas (changes).
- Plots adjust to your screen size.
- Controls work with touch on mobile devices.

---

## Mobile use

### On mobile
- All visualizations adapt to mobile screens.
- Tap and pinch to interact with plots.
- Navigation is simplified on mobile.
- CSV downloads work in mobile browsers.

### Tips for mobile
- Portrait orientation usually shows plots better.
- WiFi is recommended for faster loading of the interactive elements.
- Use the latest version of your mobile browser.

---

## Troubleshooting

### Common issues and solutions

#### Plots not loading
- Check your internet connection; the interactive features need it.
- Refresh the page; this often fixes loading problems.
- Clear the browser cache, which can affect plot rendering.

#### Slow performance
- Close other tabs to free browser resources.
- Check your network; a slow connection slows the interactive plots.
- Wait for the first load, which includes all data processing.

#### Download issues
- Check your downloads folder; files are saved to the default download location.
- Make sure the browser allows automatic downloads.
- Right-click the download button and choose "Save Link As".

#### Mobile display issues
- Try both portrait and landscape orientation.
- Double-tap a plot to reset its zoom.
- Refreshing the page can clear display glitches.

---

## Best practices

### For data analysis
1. Start with Latest Data for an overview of the current state.
2. Compare it with the historical trends.
3. Export the datasets you need for further analysis.
4. Use several plots together.

### For reporting
1. Use browser screenshot tools to capture visualizations as images.
2. Include the CSV data so readers can check the numbers.
3. Always state the database version in reports.
4. Explain what the metrics mean for your audience.

### For monitoring
1. Visit the dashboard regularly to follow changes.
2. Use the historical trends to spot significant changes.
3. Watch the completeness and annotation metrics.
4. Follow the entity counts and author contributions.

---

## Getting help

### Other resources
- The `/status` page shows real-time system health.
- README.md has the technical details.
- Contact the development team for bugs or feature requests.

### Contact
For technical support or questions about the dashboard:
1. Check this guide, which answers the most common questions.
2. Read README.md for technical details.
3. Contact the VHP4Safety development team.

---

## Updates

### How the dashboard changes
New visualizations and metrics are added over time, and interactivity, export options, loading speed, reliability, and navigation are improved.

### Staying up to date
- The dashboard shows the latest AOP-Wiki data automatically.
- Major updates are announced through the appropriate channels.
- Suggestions from users guide changes to the dashboard.
