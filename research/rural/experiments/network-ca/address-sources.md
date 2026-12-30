# Individual location–road maps: correction to the Census block maps

Created December 2, 2026. These maps retain the five previously selected counties but replace Census block reference points with unaggregated source locations. The earlier 50-county clustering has not been re-estimated; its five types remain provisional. The new sources have different coverage/meaning and do not justify reusing the previous numeric population-clustering features.

## What each point represents

| County | Point layer | Records shown |
|---|---|---:|
| Woodward, OK | USDOT NAD address coordinates | 10,856 |
| Montgomery, MO | One point inside each Overture building footprint | 13,729 |
| Sanilac, MI | One point inside each Overture building footprint | 40,411 |
| Tillamook, OR | USDOT NAD address coordinates | 21,651 |
| Esmeralda, NV | One point inside each Overture building footprint | 1,589 |

Red markers retain the address source's longitude/latitude. Purple markers are `representative_point()` locations within individual source building polygons, calculated in the local projected CRS. They mark one building each; they are not Census block centroids, bin centroids, randomly distributed synthetic demand, or aggregated clusters. All markers have equal size within a panel. No sampling, spatial thinning, road snapping or point jitter was applied. Coincident points overlap: Tillamook has 21,651 records at 21,649 distinct coordinates. Other displayed point layers have distinct IDs and distinct coordinates.

The detailed maps also draw the actual individual building polygons. Those outlines carry more positional information than a dot. The selected close-ups show town edges and/or roadside development; they are illustrative windows, not randomly sampled neighborhoods. Dashed boxes on the county overview show each detail window. Scale bars differ across panels.

## Address sources and coverage checks

USDOT National Address Database, compiled September 30, 2026:
https://services.arcgis.com/xOi1kZaI0eWDREZv/arcgis/rest/services/Address_Points_from_National_Address_Database_view/FeatureServer/0

Dataset description: https://data.transportation.gov/dataset/National-Address-Database-NAD-File-Geodatabase/yw36-suxr

Counties were queried via state and bounding envelope, paginated in OBJECTID order, then filtered by their source County attribute. Returned row counts matched the independent envelope count queries; OBJECTIDs are unique. Only source ID, geometry and limited provenance/classification fields were requested; no full address strings, resident names or owner information were extracted.

Woodward records are contributed by the State of Oklahoma: 10,740 are explicitly labeled Structure - Rooftop, 106 Site, 9 Property Access, and 1 Unknown. Tillamook records come from the Oregon Department of Administrative Services; all 21,651 have Placement = Unknown. These are retained source positions, not independently surveyed household coordinates. The points cannot all be described as equally accurate rooftop locations.

Sanilac and Esmeralda had zero NAD records in their state-filtered envelopes. Montgomery's envelope had 49 records belonging to neighboring coverage; no usable county-wide address layer was found. Overture November 2026 address extracts were also checked for these three counties and contained zero county-interior records after boundary filtering. Thus a missing source was not mistaken for zero residences or zero demand.

## Building sources

Overture release 2026-11-18.0, buildings/building:
https://docs.overturemaps.org/guides/buildings/
https://stac.overturemaps.org/2026-11-18.0/buildings/building/collection.json

Contains contributions from Microsoft ML Buildings and OpenStreetMap contributors. Buildings are mapped roof/structure footprints, often inferred from imagery; they are not verified occupied residences. Nonresidential buildings, farm outbuildings, sheds, commercial buildings and vacant structures can be present. Most records in these counties do not have a usable building-use classification, so a residential-only filter would create large coverage bias. No such filter was imposed.

The building theme is distributed under ODbL 1.0. The local extracted building datasets and building-derived point GeoJSON files retain that license; source attribution is shown on the figures. Per-record source metadata remains in the raw extracts. A building can list multiple source contributions; source contribution counts are not mutually exclusive totals.

A spatial STAC file index identified the 1–2 relevant public GeoParquet files per county. Exact bounded SQL queries are preserved in raw/query_buildings_*.sql and raw/query_addresses_*.sql. Public Azure mirrors were used for the completed building extracts. Geometries were filtered to buildings whose internal representative point is inside the county's Census 2020 cartographic outline. There are 17,507 Woodward, 13,729 Montgomery, 40,411 Sanilac, 26,862 Tillamook and 1,589 Esmeralda building polygons in the plotted county layers. All building IDs were checked for uniqueness.

## Roads and spatial accuracy

Roads are the previously downloaded county Census TIGER/Line 2025 geometries. MTFCC S1100/S1200 are emphasized as major roads; S1400/S1630 are shown as local roads/ramps; S1740 is drawn faintly for private/service access context. Line geometry does not verify public access, pavement, bus suitability, travel speed, current conditions or legal turns. Roads terminate at county file boundaries in the overview; those endings do not establish real dead ends. The 2020 cartographic county boundary is approximate, especially at shorelines and narrow boundary features.

Address positions and building footprints were NOT moved toward roads. A building's offset from a road can reflect its real setback/driveway, omission of private access roads, or errors in either source. Positional error has not been independently measured against surveys or current imagery. No exact nearest-road distance, route accessibility, demand rate, occupied-household count or source completeness estimate is claimed.

The red address records and purple buildings are different entities. Their counts must not be compared as equal passenger counts or equal household counts. These maps support inspecting settlement–road geometry; transportation demand remains unobserved.

## Outputs and reproduction

- all-five-source-locations.png/pdf: county overview with every retained point.
- all-five-road-detail.png/pdf: detailed source-coordinate/footprint maps.
- five-counties-overview-and-detail.pdf: five pages, one overview-plus-detail pair per county.
- A–E individual PNG pairs and points-A–E GeoJSON layers.
- map-data-summary.json: counts, source contribution counts, placement labels, projections and zoom windows.

`plot.py` reproduces the maps from cached sources using the existing optimization Python environment. `probe.py` and `fetch_nad.py` retrieve NAD data; `index_overture.py` and `fetch_overture_selected.py` perform the bounded Overture extraction. Downloads require DuckDB. Data were retrieved on December 2, 2026. No manuscript or model code was changed.

Validation: returned NAD counts and IDs checked; Overture footprint IDs checked; displayed layer counts checked; original NAD coordinate transformations spot-checked; county and detailed overview PNGs visually inspected. The original Census-based maps are retained separately for provenance but are not suitable for interpreting precise address–road alignment.
