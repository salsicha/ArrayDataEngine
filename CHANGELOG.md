# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Versions 0.1.0 and 0.2.0 were repository development milestones. They were not
published to PyPI or tagged as GitHub releases. Version 0.3.0 was the first
registry release.

## 0.4.0 - Unreleased

### Added

- Indexed topic and time-range reads for `McapSource` and `McapBuffer` using
  MCAP summary chunk indexes (`SeekingReader`) and per-segment metadata
  (`segment_meta` topic bounds and counts), plus negative-index pushdown in
  `McapBuffer.iter_topic_chunks()`.
- `ade` CLI support for Parquet analysis and FLIR imagery: `ade parquet`,
  `ade restore`, `ade loop-closures`, and `--flir` / `--use-capture-time` on
  `ade info`, `ade topics`, `ade export`, and `ade ingest`.
- Standalone `.fff` files and `use_capture_time=True` in `DataSources` /
  `ImgSource` for FLIR radiometric sequences, plus an offline FLIR R-JPEG /
  `.fff` walkthrough in `notebooks/tiff.ipynb`.

- 16-bit thermal imagery: `thermal_agc()` (robust percentile stretch or plateau
  histogram equalization), `colorize_thermal()`, and radiometric
  `radiometric_to_temperature()` / `temperature_to_radiometric()` (FLIR
  TLinear); multi-page TIFF stacks yield one message per page; the image
  `VisTool` scales frames deeper than 8 bits by percentiles and takes `cmap`.
  The LWIR notebooks (`tiff`, `pulsed_encoded_beacons`, `demo`) map raw
  counts for display with `thermal_agc` / `colorize_thermal`.
- FLIR radiometric JPEGs (R-JPEG) and `.fff` files: `read_flir_radiometric()`
  returns the raw counts with the file's `FlirCalibration` (Planck constants,
  emissivity, reflected temperature, object distance, atmosphere, IR window),
  and `flir_raw_to_temperature()` / `flir_temperature_to_raw()` apply the
  Planck, emissivity and atmospheric model (the linear TLinear model of
  `radiometric_to_temperature` does not apply to these files).
  `DataSources(..., flir="raw" | "celsius" | "kelvin" | "fahrenheit")` reads
  R-JPEG sequences with each file's calibration in the message's `"flir"`
  metadata; `scripts/datasets/make_flir_rjpeg.py` writes synthetic R-JPEGs.
- MCAP is the default for new persistent buffers and CLI ingests; existing
  Arrow/TileDB stores keep their backend. MCAP stores use resumable segments.
- Shared Parquet staging budgets, schema-partitioned analysis caches with
  reference/copy fidelity policies, and byte-exact original MCAP restoration.
- Recording loop closure automatically queries Parquet pose columns and loads
  candidate point-cloud pairs with explicit timestamp alignment tolerance.

- `McapRecorder` for incremental recording of NumPy messages and original
  encoded payloads, explicit chunk flushing and optional fsync; the `mcap`
  extra and lazy mixed ADE NumPy / ROS 2 CDR playback through `DataSources`,
  with per-encoding/schema decoder hooks for additional formats.
- Variable-size topics: point clouds (and topics listed in
  `DataBuffer(ragged_topics=...)`) are stored padded to a capacity
  (`DataBuffer(max_points=...)`, default 30000 rows) with each message's real
  length. Results carry `lengths`, row functions receive trimmed rows, and
  `TopicView.rows()`, `topic_rows()`, and `topic_lengths()` return them; `.npz`
  exports round-trip `lengths`.
- `max_points` and `topics=` options on `DataSources`, `BagSource`, and
  `DB3Source`; point-cloud messages carry `point_count`; NavSatFix messages
  carry `status` and `position_covariance`; image messages carry `encoding`.
- `compressedDepth` CompressedImage decoding, and decoding DepthAnything
  calibration messages through definitions embedded in the bag.
- `DataBuffer.compact()` (TileDB merge and vacuum), TileDB `backend_options`
  (`flush_bytes`, `consolidate_max_bytes`), and `row_overhead_bytes`.
- `pose_to_trajectory`, `sensor_to_trajectory(kind="pose")`,
  `sample_elevation_at_latlon`, `bounds=`/`index=` on
  `sample_elevation_at_navsat`, and `north_up`/`(dx, dy)` resolution on
  `dem_grid_to_points`, `transform_dem_grid`, and `project_dem_to_image`.
- `nearest_time_index(assume_sorted=...)`; TUM/KITTI export accepts pose and
  odometry topics.
- `ade --max-points`, `ade ingest --force`, and an `ade_source.json` record of
  the recording behind each ingested store.
- `scripts/run_notebooks.py` runs the notebooks in isolated copies, offline or
  against real data. `scripts/datasets/` fetches and checksums the test
  datasets (KITTI, MOT17, SRTM, CIFAR-10), converts KITTI raw drives to ROS 2
  bags, generates synthetic Boson LWIR beacon sequences, and checks the
  Earthdata download with your credentials.
- `DataSources("DEM", ...)` forwards `base_url` and `allow_insecure_http`.
- `scripts/datasets/mock_earthdata.py`: a synthetic NASA Earthdata (login
  redirect, session cookie, pre-signed S3 hand-off, synthetic SRTM tiles)
  that the tests and the `earthdata-mock` notebook profile use to exercise the
  authenticated download path offline.
- `register_with_fixed_pattern()` registers image sequences from sensors with
  fixed-pattern noise (thermal cameras), where plain phase correlation reports
  no motion.
- `SourcePipeline.to_buffer()` / `persist_to_tiledb()` accept `max_points`,
  `ragged_topics`, and `backend_options` for the buffer they create.
- Image sources accept wildcard extensions such as `frames/*.tif*` and skip
  non-image files the pattern matches.
- `sensor_msgs/CompressedImage` decoding for CDR and rosbridge JSON payloads
  (requires OpenCV), and `get_topic_types()` on ROS sources.
- `DataBuffer.close_completed()`, `DEMSource(allow_insecure_http=...)`, and
  `.tif` image inputs.
- `north_up` on every DEM helper that maps rows to `y`; `resolution` accepts
  `(dx, dy)`; `mosaic_dem_tiles` merges shared SRTM edges and masks voids.
- `twist_frame` on `transform_odometry` and `odometry_to_trajectory`,
  `scale_camera_matrix(half_pixel_centers=...)`, `distortion=` on
  `colorize_points`, `sample_image_at_points`, `points_to_depth_image`, and
  `rgbd_to_points`, `refine=` on plane/ground segmentation, `channel_axis=` on
  `image_gradients` and `augment_image`, and `from_initial=` on
  `propagate_trajectory_covariance`.
- `PipelineCancelled.partial` holds the rows a cancelled `collect()` gathered.
- `describe_topic` reports `non_monotonic_count` and `nonfinite_ts_count`.
- `ade --debug` (or `ADE_DEBUG=1`) shows tracebacks; `ade export` stores
  per-message `lengths` for zero-padded ragged topics.

### Changed

- The notebooks were rewritten for the current API. They run offline on the
  example recording, `SyntheticSource`, or seeded synthetic data, take their
  own data through `ADE_*` settings, and no longer hard-code dataset paths or
  credentials.
- Every ROS read path returns the same messages: short type names, log-time
  fallback for zero stamps, and point clouds at their real size `(N, 3)` with
  non-finite rows dropped, in the field dtype (float64 stays float64). There is
  no point limit by default; with `max_points` set, larger scans are skipped
  with a warning. Undecodable messages are skipped instead of ending the stream.
- Every source returns colour images as RGB (or RGBA), including `bgr8`,
  CompressedImage, and `ImgSource` (`color_order="bgr"` restores OpenCV order).
- Row functions passed to `map`/`filter`/`reduce` receive the timestamp and id
  only when they ask for them (parameters named like `ts`/`id`, or a plain
  function or lambda of your own with two or three required positional parameters).
  NumPy ufuncs, `functools.partial`, `operator.itemgetter`, and library
  operations receive just the data, so `map(voxel_downsample)` raises instead
  of using a timestamp as the voxel size.
- `get_topics()`/`get_count()` list only topics whose type can be decoded.
- `DataSources(..., topics=[...])` raises `ValueError`, listing the available
  topics, when a requested topic is not in the recording, instead of silently
  yielding nothing.
- Unknown image encodings raise instead of returning raw bytes; OpenCV-style
  (`32FC1`, `16SC1`, ...), Bayer, and YUV422 encodings are decoded.
- The DepthAnythingCalibration body `frame_id` is exposed as
  `calibration_frame_id` instead of overwriting the header frame.
- `transform_odometry` leaves the body-frame twist unchanged by default, and
  `odometry_to_trajectory` rotates it into the parent frame, matching
  `nav_msgs/Odometry` semantics.
- NavSat conversions use exact WGS84 geodetic/ECEF/ENU math.
- `verify_loop_closures` always gates fitness (2×`voxel_size`, or 3× the
  median point spacing when no distance is given) after registering coarse to
  fine, so ordinary odometry drift still converges; `inlier_rmse` is
  point-to-point for every ICP method.
- Undistortion iterates to a tolerance, falls back to a damped Newton solve
  where the fixed-point iteration does not converge, and returns NaN for points
  with no valid solution.
- `convert_image_dtype` follows `skimage.util.img_as_*` for every type pair,
  including 64-bit targets.
- DEM aspect is a compass bearing in `[0, 2π)` with NaN for flat cells, and
  `sample_grid` returns NaN outside the grid instead of clamping.
- Memory and TileDB buffers reject messages whose dtype or trailing shape
  differs from the topic's instead of broadcasting or casting them; safe
  widening casts are applied.
- `DataBuffer(topics=...)` limits what is buffered and the in-memory ring grows
  as messages arrive; `get_buffer()` returns only filled rows in time order;
  `get_size()` is the number of stored rows on every backend.
- TileDB batches writes and compresses attributes with Zstd: ingesting the
  example bag takes 6.5 s and 119 MB instead of ~100 s and 900 MB. Closing never
  vacuums or rewrites payload fragments, so concurrent readers keep working;
  use `compact()` for a full merge.
- Pipelines without row operations pass whole chunks through and copy data
  once; `align_nearest`, quaternion interpolation, neighbour searches (SciPy
  `cKDTree` when available, memory-bounded chunks otherwise), normals, and
  DEM meshing are vectorized.
- `ade ingest --backend` auto-detects an existing store (new stores default to
  MCAP) and refuses non-store directories; `ade demo` sizes its buffer to the
  data.
- Removed unused packages from the `ros` and `ml` extras; the `visualization`
  extra now includes `opencv-python`.

### Removed

- Unused `TopicSource` and `ros2_numpy`-based sensor code paths.
- `ros2_numpy` from the Docker image, and `rasterio` and `tiledb-ml` from the
  `dem` and `tiledb` extras; nothing uses them any more.

### Fixed

- Arrow stores publish fragments and manifests atomically, record committed
  fragments, and reconcile legacy fragment counts when resuming interrupted ingests.
- Arrow reads preserve per-message frame IDs through maps and collection, and
  frame filters exclude messages with missing frames even in older stores.
- Arrow appends reject dtype changes before staging incompatible messages.
- ROS1 and rosbag2 point-cloud readers use the built-in NumPy decoder instead
  of requiring the undeclared `ros2_numpy` dependency.
- Distinct escaped storage paths and TileDB group member names prevent topic
  collisions; existing stores retain their original locations when reopened.
- Persistent source pipelines resume from checkpoints without skipping rows twice,
  including filtered, multi-topic ingests.
- Standalone SQLite ROS bags use the existing sensor converters for standard CDR
  messages unsupported by the lightweight decoder, including IMU, image,
  odometry, and NavSatFix messages (requires the `ros` extra).
- Arrow appends copy staged arrays so reusing an input array cannot change
  messages waiting to be flushed.
- Source pipelines can append into empty Arrow buffers without invoking TileDB
  initialization.
- In-memory buffers retain each message's frame ID through ring wrapping,
  views, maps, filters, windows, and sequential or parallel topic collection.
- Leaving a `DataBuffer` context only marks complete topics closed, and Arrow
  resumes partial topics that older versions marked closed.
- Resuming a persistent pipeline checks the checkpoint against the stored
  per-topic counts, so rows lost before a flush are replayed instead of skipped.
- Checkpoints stay in step with delivered rows after errors, early stops,
  cancellation, and parallel execution.
- Arrow reads no longer flush or rewrite manifests, stale handles refuse to
  overwrite another writer's commits, unsupported payloads are rejected on
  append, `close()` attempts every topic, single-row reads load only the
  needed row groups, and the directory is fsynced after publishing.
- TileDB returns empty results for queries matching no rows, handles
  out-of-order timestamps, keeps per-message frame IDs, indexes subscripts by
  message count, opens in existing empty directories, accepts direct appends
  and callable sources, and never deletes written arrays when reopening.
- Spatial pushdown handles organized point clouds; the memory backend returns
  empty results for topics not yet received and stores non-ASCII names.
- Buffering the example ROS1 bag's variable-size point clouds no longer fails.
- rosbag2 bags without embedded message definitions (Humble and older), lone
  SQLite `.bag` files, bare `.mcap` files, and `.db3` directories without
  `metadata.yaml` open; a mistyped chunk path raises instead of reading a
  neighbouring bag.
- SRTM downloads use NASA LP DAAC's cloud archive
  (`data.lpdaac.earthdatacloud.nasa.gov`); the e4ftl01 Data Pool the default
  URL pointed at is retired and returned 404 for every tile. `base_url` may
  be a per-tile template containing `{name}`.
- Earthdata credentials are sent only over HTTPS to the login or tile host;
  DEM tiles download once, cache writes are atomic, and southern/eastern tile
  names are correct.
- XCDR2/PL_CDR payloads and malformed PointCloud2 layouts raise clear errors;
  ROS1 rosbridge stamps and whitespace-prefixed JSON are handled.
- Callables receive `ts`/`id` only when they require them, so
  `map(np.linalg.norm)` and functions with optional parameters work.
- Pipelines accept scalar, string, object, and differently shaped map outputs;
  `DatasetQuery.collect()` keeps `frame_ids`; progress callbacks fire at every
  interval in parallel mode.
- Alignment, resampling, and rolling joins handle unsorted or NaN timestamps;
  linear resampling honours `tolerance` and keeps the last grid point.
- `save_topic_npz` returns the written `.npz` path, stores ragged and string
  data without pickle, and round-trips frame IDs.
- Phase-correlation shift estimation applies a Hann window and works on
  natural, non-periodic images.
- `navsat_to_enu` wraps longitudes across ±180°; default NavSat references skip
  NaN and no-fix samples; zero quaternions become NaN instead of raising; nav
  helpers accept `DataBuffer.get_buffer()` topic arrays.
- `point_to_plane_icp` converges for clouds far from the origin;
  `multi_scale_icp` reports gated final metrics and actual iterations;
  nearest-neighbour search no longer needs O(Q·N) memory; a single NaN point no
  longer breaks outlier filtering, ICP, downsampling, or normals.
- Distorted projection no longer folds far off-axis points back into the image;
  `CameraModel` supports `==` and hashing; `voxel_downsample` keeps fractional
  means for integer input.
- `convert_image_dtype` preserves zero and round-trips signed integers;
  `normalize_image` ignores NaN; `dem_to_mesh` faces point up;
  `traversability_map` stays in `[0, 1]`.
- Multi-worker PyTorch iterable datasets no longer duplicate samples; time
  splits sort by timestamp; NaN groups are kept; collation schemas and integer
  dtypes are stable.
- `ade info --messages` handles variable-size clouds and shows frame IDs; `ade`
  rejects non-positive `--stride`/`--limit`/`--duration` and reports missing
  files, unsupported message types, and missing extras as one-line errors.
- The HTML point-cloud viewer drops NaN/Inf points and fits the view to the
  data; `Visualizer("image").show()` no longer requires an argument or writes
  `filename.gif` into the working directory; colormaps load through
  `matplotlib.colormaps`.

- Sources no longer zero-pad point clouds, which made ICP report zero motion,
  outlier filters keep only padding, plane fits pass through the origin, and
  radius searches run out of memory.
- Arrow stores written by 0.3.1 resume bool topics and open despite a truncated
  fragment; a non-store `manifest.json` (for example in a web project passed to
  `ade ingest -o`) is never adopted or overwritten; a second creator of the same
  topic is refused; files follow the umask and stale temp files are removed.
- TileDB no longer creates groups inside Arrow stores or on read-only opens,
  resumes unicode and half-created topics, treats derived topics as unbounded,
  and handles NaN timestamps.
- Callables without a usable signature (`functools.partial`, `itemgetter`,
  `methodcaller`) work in `map`/`reduce`; unmapped rows keep their dtype;
  `.npz` files store bytes rows exactly; a raising progress callback no longer
  loses a row; `to_buffer(buffer=...)` resumes against the store; checkpoints
  are JSON-safe and never cover undelivered rows.
- Split recordings whose `.db3` and `metadata.yaml` disagree on the
  serialization format (as the mapeverything recorder writes them) read
  through the built-in SQLite reader; rosbags 0.11.6 returned no messages for
  them.
- A corrupt CompressedImage or PointCloud2 header no longer ends the stream;
  rosbridge-JSON bags labelled `cdr` decode consistently; bags with partial or
  unparsable embedded definitions, WAL bags in read-only directories, and UNC
  paths open; upper-case extensions are recognised.
- Multi-worker PyTorch datasets transform each sample once; quaternion
  smoothing keeps NaN rows NaN; `image_gradients` axes, `transform_odometry`
  covariances, and DEM nearest-sample ties are correct; `split_topic` and
  `iter_ml_windows` keep `lengths` and frame IDs.
- Scalar out-of-range or NaN queries to `sample_grid` and the elevation
  samplers return NaN instead of raising; `visualizers.dem.VisTool.merge_geotiffs`
  keeps shared SRTM edges once; the video `VisTool` no longer opens an empty
  figure when created.
- `McapBuffer.flush()` cleans up pending segments and rolls back uncommitted
  metadata if finalizing a segment fails, accepts leftover `ade_source.json`
  fingerprints when initializing an empty ingest directory, and supports
  negative index pushdown in `iter_topic_chunks()`.
- `mcap_to_parquet()` rejects existing regular files cleanly and handles
  existing empty destination directories cross-platform; `parquet_to_mcap()`
  creates missing parent directories and falls back from hard-linking on
  filesystems that do not support `os.link`.
- `models.image.align_images()` handles exposed y-shift borders and accepts
  `crop=True` to trim frames to their common valid overlap; `visualizers.bbox`
  imports PyTorch lazily and adds `remove_empty` to `BoxList.crop()`.
- The release workflow installs the `dem` extra so Earthdata mock tests run in
  release verification; removed the unused `rospypi` `--extra-index-url` from
  `requirements.txt` and deduplicated `Dockerfile` setup steps.
- `ade` refuses to resume a store from a different recording, gives one-line
  errors for corrupt, empty, or Git LFS pointer recordings and unwritable
  outputs, exits 130 on Ctrl-C, parses `ADE_DEBUG` values, and lists topics it
  cannot decode with the extra they need; the point-cloud viewer no longer
  keeps the process alive when Open3D is installed.

### Security

- The Docker image fetches the ROS apt key over verified TLS and no longer ships
  a fixed or empty Jupyter token.
- Dropped `--extra-index-url https://rospypi.github.io/simple/` from
  `requirements.txt` to eliminate dependency-confusion risk.
- Earthdata credentials are sent only over HTTPS to the tile host (matching
  port) or the Earthdata login host, including on redirects from the login
  host.
- Removed the unrelated PyPI `tk` package from `requirements.txt`.

## 0.3.1 - 2026-08-14

### Fixed

- Restored the public facade on the canonical `arraydataengine` package, so
  `import arraydataengine as ADE` exposes `DataBuffer`, `DataSources`,
  `Visualizer`, the `ops` module, and the documented top-level operations.

## 0.3.0 - 2026-08-11

### Added

- **Apache Arrow / Parquet storage backend** — the new default for
  persistent stores. Each topic is a directory of Parquet fragments with a
  `fixed_shape_tensor` data column plus timestamp/name/frame-id/spatial-AABB
  columns and a JSON manifest for resume. Staged writes and bounded-readahead
  streaming keep both ingest and scans within a fixed memory budget
  regardless of dataset size. Measured against the TileDB backend on a
  1.1 GB point-cloud workload: ~14x faster ingest, ~9x faster full scans,
  ~30x faster time-range reads, and ~45% less disk.
- `DataBuffer(backend=...)`: `"memory"`, `"arrow"`, or `"tiledb"`. When
  omitted, `use_db=True` selects Arrow for new stores and auto-detects
  existing TileDB stores so previously written datasets keep working.
- `DataBuffer(backend_options=...)` exposes the Arrow tuning knobs:
  `flush_bytes` (default 32 MB), `row_group_bytes` (16 MB), `compression`
  (`"zstd"`), `batch_readahead`/`fragment_readahead` (1), `use_threads`
  (False). Documented in the README and `arraydataengine.buffers.arrow_buffer`.
- `ade ingest --backend {arrow,tiledb}` (default arrow) and
  `SourcePipeline.to_buffer(backend=...)`; `persist_to_tiledb()` keeps
  writing TileDB as its name promises.
- `arrow` optional dependency extra (`pip install "arraydataengine[arrow]"`).

### Changed

- The canonical import package is now `arraydataengine`; the distribution no
  longer ships the conflicting `ade` import package. The `ade` CLI command is
  unchanged, and `ArrayDataEngine` remains as a convenience facade.
- Persisted Arrow topics are directly readable by Polars, DuckDB, pandas,
  and any other Parquet consumer.
- The Arrow backend rejects `buffer[i] = ...` in-place writes (immutable
  fragments); use `backend="tiledb"` when cell updates are needed.

## 0.2.0 (development milestone) - 2026-07-16

### Added

- **`ade` command-line interface**: `ade info` (topics, counts, duration,
  optional per-topic rate/jitter/value stats), `ade topics`, `ade export`
  (topic to portable `.npz`), `ade ingest` (any source into a TileDB group,
  zero-padding ragged point-cloud topics), `ade viewer` (interactive HTML
  point-cloud viewer, no open3d needed), and `ade demo` (a full synthetic
  showcase: stitched point-cloud map, TUM trajectory, and NPZ export with no
  input files).
- **`SyntheticSource`**: deterministic multi-topic synthetic data (IMU,
  odometry, point clouds, navsat, images) simulating a circular trajectory
  with geometrically consistent scans — try the library with zero data files.
- **rosbridge JSON payload support**: `.db3` bags recorded through
  rosbridge/foxglove (JSON envelopes instead of CDR) now decode PoseStamped,
  PointCloud2 (base64 data), NavSatFix, and DepthAnythingCalibration
  messages; malformed payloads are skipped with a warning instead of making
  the whole bag unreadable.
- **MCAP support**: rosbag2 directories with MCAP storage work end-to-end,
  and bare `.mcap` file paths route to the bag reader.
- **Topic statistics**: `describe_topic` / `describe_dataset` /
  `format_describe` — counts, time range, rate, inter-message jitter, data
  schema, and value statistics.
- **Trajectory interchange**: `write_tum_trajectory` / `read_tum_trajectory`
  (TUM format, compatible with `evo` and RGB-D tooling) and
  `write_kitti_trajectory` (KITTI odometry format).
- **Topic persistence**: `save_topic_npz` / `load_topic_npz` — portable,
  pickle-free `.npz` round-trip for buffered topics with metadata.

## 0.1.0 (development milestone) - 2026-07-16

Initial packaged development milestone; not published to PyPI.

### Added

- `DataSources` adapters for image globs, ROS1 `.bag`, ROS 2 `.db3` (single
  chunks and split rosbag2 directories), and SRTM DEM tiles.
- `DataBuffer` rolling in-memory buffers (NumPy backend) and persistent
  TileDB-backed storage with resumable ingest.
- `arraydataengine.ops`: NumPy-first operations for topics and datasets — lazy
  pipelines with map/filter/reduce, time/index/frame/spatial selection pushdown,
  chunked iteration, checkpoint/cancel/resume, point-cloud processing
  (voxel/outlier filters, ICP registration, ground segmentation), navigation
  math (IMU integration, ENU/NED, navsat conversion), DEM utilities
  (mosaic, hillshade, slope/aspect, traversability), image operations, and
  small ML dataset helpers.
- Point-cloud (native/embedded/HTML) and video visualizers.
- Two rounds of full-codebase review fixes (~60 correctness bugs) with a
  regression test suite.
