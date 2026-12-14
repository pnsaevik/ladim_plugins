# Changelog

All notable changes to the project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [2.12.4] - 2026-12-14
### Fixed
- egg: The example configuration declares the state variables `temp` and
  `salt`, which are set by the IBM.


## [2.12.3] - 2026-12-11
### Changed
- mine: The bottom velocity is requested without the argument `tstep`,
  which is the default (the current time). This prepares for a ladim
  version without `tstep`; older ladim versions work as before.


## [2.12.2] - 2026-12-11
### Changed
- The gridforce modules of nk2d and thredds accept the time [seconds since
  the epoch] as the optional argument `time` of `update`, in addition to the
  time step `t`. This prepares for a ladim version where the forcing is
  updated by time instead of time step; older ladim versions work as before.


## [2.12.1] - 2026-12-11
### Changed
- The gridforce modules of nk2d and thredds accept the time [seconds since
  the epoch] as the optional argument `time` of `velocity`, in addition to
  `tstep`, and the gridforce module of vps passes all arguments of
  `velocity` on to ladim. This prepares for a ladim version where the
  velocity is requested by time instead of time step; older ladim versions
  work as before.
### Fixed
- nk2d: The velocity was interpolated in time as if the model time was the
  start time of the simulation (the time step offset was added to the start
  time instead of the current time).


## [2.12.0] - 2026-11-19
### Changed
- Requires ladim >= 2.10.0. The vertical diffusion in salmon_lice, egg, larvae,
  saithe, lunar_eel, sandeel, chemicals, mine and sedimentation is done by ladim,
  configured by `numerics.vert_mix`. The option `ibm.vertical_mixing` is removed.
  See the History section in the README of each module.
- All reference outputs are stored as yaml (`out.nc.yaml`). The examples run
  across a whole hour, and have more particles where the coverage was low.


## [2.11.0] - 2026-11-17
### Changed
- Requires ladim >= 2.8.0, which has the `num_threads` option
- All examples set `num_threads: 2` in the gridforce section of ladim.yaml, to
  use two CPUs.


## [2.10.7] - 2026-09-28
### Changed
- Requires ladim >= 2.5.0, where the horizontal random walk uses a new,
  faster random number generator (uniform numbers with variance 1, from
  a hash of the particle identifier and time step)
- Reference outputs of the examples with horizontal diffusion
  (sedimentation, vps, mine, salmon_lice) updated accordingly. Particle
  positions and the fields sampled there change; in the mine example the
  different random walk also changes which particles are removed.


## [2.10.6] - 2026-09-28
### Changed
- Requires ladim >= 2.4.0, where Forcing.field() samples variables defined
  on w levels (such as AKs and w) at the correct levels
- Forcing.vert_mix() of the salmon lice module uses Forcing.field() instead
  of the full AKs array and its own copies of z2s() and sample3D(), which
  are removed


## [2.10.5] - 2026-09-28
### Changed
- Requires ladim >= 2.3.7, where scalar forcing fields below the lowest
  s-level are taken from the lowest level
- Reference output of the saithe example updated accordingly
- The bottom temperature of the sandeel module is now sampled using
  forcing.field() at the bottom depth, instead of indexing the full
  temperature array of the forcing module
- The copied ROMS code in the chemicals module stays frozen at ladim 2.3.5.
  Comments describe the fixes of ladim 2.3.6 and 2.3.7 that are not applied


## [2.10.4] - 2026-09-28
### Changed
- Requires ladim >= 2.3.6, where scalar forcing fields (e.g. temp, salt) in
  the first forcing interval are taken from the latest forcing time at or
  before the model time
- Reference output of the shrimp, egg, larvae, saithe and salmon_lice
  examples updated accordingly


## [2.10.3] - 2026-09-28
### Changed
- The gridforce module of salmon_lice now includes its own copies of z2s()
  and sample3D(), instead of importing them from ladim.gridforce.ROMS
- The gridforce module of chemicals now includes a copy of the Grid and
  Forcing classes of ladim.gridforce.ROMS (ladim 2.3.5), instead of
  inheriting from them


## [2.10.2] - 2026-08-03
### Changed
- Build engine is now upgraded to GitHub Actions v7


## [2.10.1] - 2026-08-03
### Fixed
- Deprecated fixture scoping that caused failed tests


## [2.10.0] - 2026-03-18
### Added
- Infectivity added to salmon lice output
### Fixed
- Degree-days computation in salmon lice module is now capped at 5 degrees


## [2.9.3] - 2026-02-03
### Added
- Options added to sinking velocity function, sinkvel(), in the sedimentation module


## [2.9.1] - 2026-01-19
### Fixed
- Tests do no longer require attribute match for ladim output


## [2.9.0] - 2026-01-06
### Fixed
- Module shrimp now reflects vertical mixing against both bottom and top


## [2.8.2] - 2025-08-13
### Added
- New module nk2d for streaming 2D forcing fields from thredds server
### Removed
- Module nk800met was outdated and not in use, and is removed

## [2.7.0] - 2025-08-13
### Added
- New jitter option in sedimentation module

## [2.6.1] - 2025-08-13
### Fixed
- Thredds module download cache invalidation now works

## [2.6.0] - 2025-08-13
### Added
- Thredds module, which allows the use of a thredds server to provide
  s-coordinate netCDF files as forcing.

## [2.5.2] - 2025-05-20
### Fixed
- Gridforce module in chemicals plugin now inherits from main ladim gridforce.
  This allows particles near the boundary of the model area.

## [2.5.1] - 2025-03-28
### New
- Added stub VPS module
### Fixed
- Rename multiplicity parameter in salmon lice module so that it is consistent

## [2.4.1] - 2025-03-03
### Changed
- Salmon lice particles now dies at 170 degree-days instead of 200

## [2.4.0] - 2025-01-29
### Changed
- Updated gridforce modules of "chemicals" and "nk800met" to facilitate
  future Ladim improvements

## [2.3.2] - 2024-12-10
### Added
- Saithe module with individual directional behaviour

## [2.2.0] - 2024-09-25
### Added
- Lifespan option to chemicals module 

## [2.1.0] - 2024-09-13
### Changed
- Salmon lice model now differentiates between different planktonic life stages. Salinity preference settings are tuned
  to match observed vertical distribution of lice when NorKyst v3 is used as forcing. 

## [2.0.4] - 2024-04-25
### Fixed
- Minor error in sedimentation and mine yaml files

## [2.0.3] - 2024-04-25
### Added
- Sedimentation module: Allow skipping vertical diffusion

## [2.0.2] - 2024-04-25
### Added
- Sedimentation module: Allow skipping resuspension check

## [2.0.1] - 2024-04-24
### Added
- Sedimentation module: Auto sinking velocity if unspecified at release

## [2.0.0] - 2024-03-20
### Changed
- Updated examples so that they work with Ladim v2

## [1.9.5] - 2024-03-20
### Changed
- Modifications to IBM's to comply with new Ladim API format

## [1.9.4] - 2024-01-11
### Fixed
- Updated various deprecated code in modules and test framework
- Package now works for python 3.12

## [1.9.3] - 2023-10-24
### Added
- Auto upload to PyPI  

## [1.9.2] - 2023-08-28
### Changed
- Migrate from CircleCI to GitHub Actions  

## [1.9.1] - 2023-04-19
### Added
- Utility function for converting output to sqlite3 format 

## [1.9.0] - 2023-01-24
### Added
- Changelog document
### Fixed
- In module `shrimp`: Bug where forcing variables were not updated 

## [1.8.0] - 2022-11
### Added
- Shrimp module

## [1.7.1] - 2022-11
### Added
- In module `salmon_lice`: Function to compute salmon lice infectivity 

## [1.6.5] - 2022-09
### Added
- In module `sandeel`: Add hatching and metamorphose behaviour

## [1.6.4] - 2022-06
### Fixed
- Bug in `nk800met` module

## [1.6.3] - 2022-06
### Fixed
- Bug in `mine` module

## [1.6.2] - 2022-05
### Added
- In module `release`: Add attributes from geojson files


## [1.6.0] - 2022-04
### Added
- Module `sandeel`

## [1.5.10] - 2021-12
### Added
- In module `chemicals`: Added coastal hyperdiffusion as a land collision avoidance method

## [1.5.9] - 2021-11
### Fixed
- In module `release`: Let output be sorted by release date, as ladim requires
  date sorting to work properly

## [1.5.8] - 2021-09
### Added
- In module `chemicals`: Added heterogeneous diffusion

## [1.4.0] - 2021-05
### Added
- Module `salmon_lice` 
- Module `utils`
- In module `release`: Allow attributes generated from statistical distributions
- In module `sedimentation`: Linear interpolation of bathymetry

## [1.3.0] - 2020-10
### Added
- Module `release`
- Module `nk800met`

## [1.2.2] - 2020-10
### Changed
- In module `chemicals`: Memory optimizations
### Fixed
- In module `chemicals`: Corrections to vertical velocity computation

## [1.2.1] - 2020-09
### Fixed
- Corrections to module `sedimentation`

## [1.2] 2020-04
### Added
- Module `lunar_eel`

## [1.1] - 2020-04
### Added
- In module `sedimentation`: Resuspension mechanics

## [1.0] - 2019-12
### Added
- Module `chemicals`
- Module `egg`
- Module `salmon_lice`
- Module `sedimentation`
