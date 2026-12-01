# Spatial overlap screening

The original raster bounding boxes from Spatial_Dataset_Audit.csv were interpreted as WGS 84 longitude/latitude (all raster CRS strings were identical), projected as four-corner polygons into WGS 84 / UTM zone 12N (EPSG:32612), and intersected with the union of each source year's training region bounding boxes. The split CSVs were identical across seeds 42, 123 and 2026 for each source year. Percentages use the evaluation region area as denominator. These are bounding-box estimates, not valid-pixel or annotation intersections. The original Windows reprojection failed due to a PROJ database version conflict; the original bounds remained available.

Temporal holdout does not imply spatial independence. Same-year validation also overlaps training coverage for some regions. Do not claim spatially independent performance or interpret these metrics as a strict geographic generalization benchmark.
