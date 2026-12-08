# Environment records

The root `environment.yml` is byte-identical to the user-supplied publication copy. Compared with the exported `MPBind-ESM2.yml`, that copy changes the environment name to `catres-graphplm` and removes the absolute installation prefix; dependency entries are unchanged.

The two version reports record the current MPBind and MPBind-ESM2 environments, whose reported Python/PyTorch/CUDA versions match. They do not identify the environment of every historical training run. `gpu.txt` records the exported server GPU information.

`cdhit_env.yml` and `cdhit-packages.txt` preserve the CD-HIT environment records (CD-HIT 4.8.1). The YAML retains the original prefix; use an explicit environment name when creating it, for example `conda env create -n catres-cdhit -f envs/cdhit_env.yml`.
