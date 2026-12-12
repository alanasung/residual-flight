# Source and changes

`sequences.npz` and `logging.json` are derived from **ALFA: A Dataset for UAV Fault and Anomaly Detection**
by Azarakhsh Keipour, Mohammadreza Mousaei and Sebastian Scherer, Carnegie Mellon University,
https://doi.org/10.1184/R1/12707963 (version 1, file `processed.zip`, 271,996,798 bytes).

- MD5, as published: `792c36aef2fd1fd19a91a53e3b3dcfdf`
- SHA-256, as downloaded: `02562756b9428aa24fbd27105f91687b38541ced8d5432766c14176573d0b4c9`
- Licence: the KiltHub record says CC BY 4.0; the README inside the dataset says CC0. This project follows
  the stricter one, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

Changes: a subset of topics, sampled causally at IMU arrivals, converted to aircraft axes and rounded to
32-bit floats and milliseconds. No coordinates are included. Rebuild with `make data`.
