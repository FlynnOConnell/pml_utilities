#!/usr/bin/env bash

# Installs pml_utilities with the rest of the PML suite (the Studio, masknmf, vnoiser) at the versions pml_envs locks,
# by running the pml_envs installer. Its environment variables (PML_ENV_NAME, PML_EXTRAS, ...) pass through.
#
# usage:
#   curl -fsSL https://raw.githubusercontent.com/FlynnOConnell/pml_utilities/main/scripts/install.sh | bash

set -euo pipefail
curl -fsSL https://gitlab.com/losonczylab/pml_envs/-/raw/main/scripts/install.sh | bash
