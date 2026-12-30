# DIVA for Apple silicon

Run these commands from the repository root on an Apple silicon Mac with the Xcode command line tools and Python 3.14. The first command prepares the local source environment, downloads the public slide and model files, and applies the VALIS compatibility patch. Omit it when the checkout is already prepared.

```sh
tools/setup_macos.sh
tools/installer/macos/build.sh
```

The build uses the prepared checkout for the Python packages. It downloads standalone arm64 CPython and the Qt 6.10.2 wheels into `build/macos`. To reuse these build tools and downloads, run `tools/installer/macos/build.sh --offline`. The script replaces only the staged DIVA app and the matching versioned image and checksum. It includes the CMU small region sample from the [public slide list](../../../data/sample-slides/SOURCES.md). No other local slide libraries are copied.

The output in `dist` is a local test image with an ad hoc app signature by default. Verify the image on a test Mac by dragging DIVA to a temporary folder and ejecting the volume. Then run the following from the checkout, substituting the app location.

```sh
.venv/bin/python tools/installer/macos/verify.py "/path/to/DIVA.app"
```

The test starts the GUI twice with temporary libraries, checks the four demo views, runs a Metal calculation, aligns the slide to a copy, and verifies the bundle signature again. It requires a logged-in desktop. The app itself does not need a separate Python installation.

## Distribution

For public release, use a Developer ID Application identity belonging to the distributor. Set `DIVA_SIGN_IDENTITY` to the full identity before running the build. This enables timestamped signatures with the hardened runtime. Test the signed copy, including training, before distribution. The script does not upload or publish anything.

Follow [Apple’s notarization instructions](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution) for the signed disk image. Staple and validate the accepted ticket, regenerate the checksum after stapling, and check the downloaded image on a separate Mac before publishing. The ad hoc build cannot be notarized.
