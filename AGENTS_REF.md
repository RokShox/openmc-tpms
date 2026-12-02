# OpenMC Workspace Folder

This file describes the rules for using the OpenMC folder as a referenced folder in the workspace that references this file (the "calling workspace").

- The "OpenMC folder" is the folder within the set of folders in the calling workspace that incudes the OpenMC repo.
- The Python API for OpenMC is rooted at ./openmc
- Read OpenMC only when needed to understand an API, dependency behavior, or an
  integration issue relevant to the calling workspace task. Prefer targeted searches
  and relevant file excerpts over broad repository scans.
- Treat OpenMC as reference-only. Do not modify its files, dependencies, generated
  artifacts, or Git state.
- If the "production" branch is not checked out, warn the user.
