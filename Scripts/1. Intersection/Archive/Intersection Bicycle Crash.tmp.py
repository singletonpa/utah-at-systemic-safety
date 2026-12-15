#!/usr/bin/env python
# coding: utf-8

# In[1]:


########################################
# Project:  UDOT-24 Systemic safety bike ped
# Authors:  Atul Subedi (atul.subedi@usu.edu)
# File:     Bicycle Crash Analysis (ArcPy-indexed)
# Date:     Summer 2025
########################################

# Load packages
import pandas as pd
import geopandas as gpd
from pathlib import Path
from IPython.display import display
import arcpy
from arcgis.features import GeoAccessor
import numpy as np
from shapely.geometry import Point


# In[2]:


# Setup #This should be sued for all the script
gdb_folder = Path(r"C:\Users\graduate\Box\UDOT-24 Systemic safety bike ped\Analysis\Analysis_ArcGIS")
gdb_name   = "Analysis_ArcGIS.gdb"
gdb_path   = gdb_folder / gdb_name

# Ensure folder exists
gdb_folder.mkdir(parents=True, exist_ok=True)

# Prefer ArcGIS-aware existence check
if not arcpy.Exists(str(gdb_path)):
    print(f"Geodatabase not found. Creating: {gdb_path}")
    out_name = os.path.splitext(gdb_name)[0]  # name WITHOUT .gdb
    arcpy.management.CreateFileGDB(out_folder_path=str(gdb_folder), out_name=out_name)
else:
    print(f"Geodatabase already exists: {gdb_path}")

# Set workspace and overwrite
arcpy.env.workspace = str(gdb_path)
arcpy.env.overwriteOutput = True

print(f"GDB Path ready to use: {gdb_path}")


# In[3]:


# -------------------------------------------------
# 0) FILE PATHS
# -------------------------------------------------
FP_BIKE = Path(r"C:\Users\graduate\Box\UDOT-24 Systemic safety bike ped\Data\Data\Crashes\Bicycle.csv")
FP_ARCPY_INT = Path(r"C:\Users\graduate\Box\UDOT-24 Systemic safety bike ped\Analysis\Analysis_ArcGIS\1_Output_Intersection\Final_Intersection_Shapefile\Final_Intersection.shp") 
FP_ALL_INT   = Path(r"C:\Users\graduate\Box\UDOT-24 Systemic safety bike ped\Data\Data\Intersections\Intersections\Intersections.shp") 

# -------------------------------------------------
# 1) LOAD DATA
# -------------------------------------------------
bike_df = pd.read_csv(FP_BIKE)
int_gdf = gpd.read_file(FP_ARCPY_INT); int_gdf.to_crs(epsg=26912)
all_int_gdf = gpd.read_file(FP_ALL_INT); all_int_gdf.to_crs(epsg=26912)

# -------------------------------------------------
# 2) SEVERITY DUMMIES
# -------------------------------------------------
severity_dummies = pd.get_dummies(bike_df['Crash Severity'], prefix='severity')
bike_df = pd.concat([bike_df, severity_dummies], axis=1)

# -------------------------------------------------
# 3) FILTER & CONVERT TO GEODF
# -------------------------------------------------
bike_df = bike_df.dropna(subset=['Longitude', 'Latitude'])
bike_df = bike_df[bike_df['Year'] >= 2020].copy()

bike_gdf = gpd.GeoDataFrame(
    bike_df,
    geometry=gpd.points_from_xy(bike_df.Longitude, bike_df.Latitude),
    crs="EPSG:4326"
)
bike_gdf_intinv = bike_gdf[bike_gdf['Intersection Involved'] == 'Y'].copy()

# Reproject to meters
bike_gdf        = bike_gdf.to_crs(epsg=26912)
bike_gdf_intinv = bike_gdf_intinv.to_crs(epsg=26912)
int_gdf         = int_gdf.to_crs(epsg=26912)
all_int_gdf     = all_int_gdf.to_crs(epsg=26912)

# -------------------------------------------------
# 4) NEAREST MATCH TO ALL INTERSECTIONS (250 m)
# -------------------------------------------------
matched_crashes_all = gpd.sjoin_nearest(
    bike_gdf_intinv,
    all_int_gdf,
    how="left",
    max_distance=250,
    distance_col="dist_to_all_intersection"
).dropna(subset=['dist_to_all_intersection'])

total_crashes   = len(bike_gdf_intinv)
matched_count   = len(matched_crashes_all)
unmatched_count = total_crashes - matched_count
print(f"Total crashes: {total_crashes}")
print(f"Matched (<=250 m): {matched_count}")
print(f"Unmatched: {unmatched_count}")

unmatched_int_crashes = bike_gdf_intinv.loc[~bike_gdf_intinv.index.isin(matched_crashes_all.index)]

# -------------------------------------------------
# 5) BUILD CROSSWALK: ALL → ARCPY (15 m buffer)
# -------------------------------------------------
buffer_gdf = gpd.GeoDataFrame(
    int_gdf.drop(columns=int_gdf.geometry.name),
    geometry=int_gdf.geometry.buffer(15),
    crs=int_gdf.crs
)

all_hit_idxs = matched_crashes_all.index_right.unique()
matched_all_intersections = all_int_gdf.loc[all_hit_idxs].copy()

crosswalk = gpd.sjoin(
    matched_all_intersections,
    buffer_gdf,
    how="inner",
    predicate="intersects"
).reset_index(names='all_idx').rename(columns={'index_right': 'arc_idx'})

# -------------------------------------------------
# 6) MAP CRASHES TO ARCPY INTERSECTIONS
# -------------------------------------------------
valid_all = set(crosswalk['all_idx'].unique())
matched_crashes_valid = matched_crashes_all.loc[
    matched_crashes_all['index_right'].isin(valid_all)
].copy()

matched_crashes_valid = matched_crashes_valid.merge(
    crosswalk[['all_idx', 'arc_idx']].drop_duplicates(),
    left_on='index_right', right_on='all_idx', how='left'
).dropna(subset=['arc_idx'])

matched_crashes_valid['arc_idx'] = matched_crashes_valid['arc_idx'].astype(int)

# -------------------------------------------------
# 7) AGGREGATE CRASHES BY ARCPY INDEX
# -------------------------------------------------
expected_labels = [
    'Fatal','No injury/PDO','Possible injury','Suspected Minor Injury','Suspected Serious Injury'
]
severity_cols_actual = [f'severity_{lbl}' for lbl in expected_labels
                        if f'severity_{lbl}' in matched_crashes_valid.columns]

summary = (
    matched_crashes_valid
      .groupby('arc_idx')
      .agg(
          crash_count=('arc_idx','size'),
          **{col: (col,'sum') for col in severity_cols_actual}
      )
      .reset_index()
)

# -------------------------------------------------
# 8) MERGE WITH ARCPY INTERSECTIONS
# -------------------------------------------------
fill_na = {'crash_count': 0, **{col: 0 for col in severity_cols_actual}}
int_bik_cr = (
    int_gdf
      .merge(summary, left_index=True, right_on='arc_idx', how='left')
      .drop(columns=['arc_idx'])
      .fillna(fill_na)
)


# In[4]:


# -------------------------------------------------
# 9) SAVE OUTPUT AS FEATURE CLASS + MAKE FEATURE LAYER
# -------------------------------------------------

# Output GDB + FC path
fc_name = "int_bik_cr"
fc_out = fr"{gdb_path}\{fc_name}"
layer_name = "int_bik_cr_layer"

# Ensure CRS
int_bik_cr = int_bik_cr.set_crs(epsg=26912)  # NAD83 / UTM zone 12N

# Save as feature class
sdf = GeoAccessor.from_geodataframe(int_bik_cr)
sdf.spatial.to_featureclass(location=fc_out)

# Make a feature layer from the feature class
if arcpy.Exists(layer_name):
    arcpy.Delete_management(layer_name)

arcpy.MakeFeatureLayer_management(fc_out, layer_name)

print(f"Feature class saved to: {fc_out}")
print(f"Feature layer created: {layer_name}")

