# Breadboard geometry and node mapping

This package separates the **electrical topology** of the breadboard from its
**image geometry**. The topology describes which holes share an electrical
node. The image geometry maps detected pixels to the logical 63-column,
five-row terminal banks.

## Current board model

- 63 numbered terminal columns.
- In the reference photograph, column 1 is on the **right** and column 63 is
  on the **left**.
- Upper terminal bank: rows A–E. The five holes in each numbered column share
  one electrical node.
- Lower terminal bank: rows F–J. The five holes in each numbered column share
  a different electrical node from the upper bank.
- The centre channel separates the two banks.
- Four 50-hole power rails are represented in the logical profile. Their
  continuity/split points must be verified on the physical board; pass
  rail_breaks=(25,) to BoardProfile.standard_830 for rails split after
  hole 25.

The terminal-bank topology lives in board_profile.py. It does not depend on
how the camera sees the board.

## OpenCV candidate detection and automatic grid fitting

Install the dependencies and run this from the repository root:

    python -m pip install -r requirements.txt
    python scripts/validate_board_calibration.py

The command uses the reference image at
data/raw/board_recog/topdown_830.jpg by default. It performs two separate
operations:

1. hole_detector.py searches broad upper/lower terminal-bank regions for
   dark, approximately circular image features using black-hat morphology and
   contour filtering.
2. grid_fitter.py estimates the terminal grid directly from those candidate
   centres. It uses the dominant image axes, clusters the five row bands,
   estimates the repeated 63-column spacing and phase, then fits/refines an
   affine transform for each bank.

**The old manually estimated BoardCalibration is not used by this fitting
path.** It no longer defines the detector's search regions and it is not used
to decide whether a candidate matches a hole. The default search regions are
coarse image-relative strips for the current top-down reference photograph.
For a different camera framing, override them with pixel coordinates:

    python scripts/validate_board_calibration.py --upper-roi 40 280 1250 410
    python scripts/validate_board_calibration.py --lower-roi 40 410 1250 550

The four values are X0 Y0 X1 Y1. Choose broad rectangles around each
terminal bank; do not draw individual hole windows.

### Generated outputs

The command writes five review artefacts under
data/processed/board_recog/:

- opencv_detection_overlay.png — orange fitted grid centres, green detected
  centres, cyan displacement lines, red unfilled grid positions, and magenta
  unmatched image candidates.
- calibration_errors.csv — one row for each logical terminal hole, including
  its bank/row/column/node ID, fitted position, detected position when
  assigned, and residual; unmatched candidates are listed separately.
- opencv_grid_calibration.json — affine coefficients for both banks,
  estimated pixel pitches, coverage, fit-residual summaries, detector
  parameters, and search regions.
- opencv_detector_diagnostics.json — contour counts, Otsu/effective threshold
  values, rejection counts for area/dimensions/aspect/circularity/contrast,
  and individual contour bounding boxes and measurements.
- opencv_missing_hole_diagnostics.png — a magnified comparison of the source
  crop, black-hat response, and binary threshold mask around the first
  unfilled grid position.

These generated outputs are intentionally not excluded by .gitignore, so
they can be committed and reviewed alongside code changes.

### Reading detector diagnostics

The detector applies filters in this order:

1. Contour area.
2. Bounding-box width/height.
3. Aspect ratio.
4. Perimeter and circularity.
5. Contour moments.
6. Local centre-to-surrounding-ring contrast.
7. Duplicate suppression.

A contour's diagnostics record contains the first rejection reason. For
example, rejection=contrast means the contour passed the earlier geometry
checks but failed the local contrast threshold. If there is no contour near
a missing grid position, inspect the black-hat and binary-mask panels:
the feature may not have become a contour at all, which points to morphology
or thresholding rather than a later shape filter.

The CLI exposes all current detector thresholds:

    python scripts/validate_board_calibration.py --blackhat-kernel 13 --min-contrast 3 --min-circularity 0.30 --min-diameter 3 --max-diameter 14

The calibration JSON records the effective detector parameters and ROI
coordinates used for each run. This makes comparisons reproducible.

### Reading the fit results correctly

The fitted grid has 630 logical positions. A detected candidate is assigned
to at most one position. Missing positions and unmatched candidates are
reported separately.

The residual is the distance between an assigned candidate and the grid fitted
from the candidate set. It measures **internal grid consistency**, not
independent ground-truth detection accuracy. A false circular feature that
happens to lie on the grid can still be assigned. Likewise, a detector can
miss a physical hole and the remaining candidates can still produce a
plausible-looking grid.

Inspect the overlay before trusting the calibration. The synthetic unit tests
check the fitting logic with known artificial grids; they do not validate
accuracy on the real reference photograph. Independent annotations or another
physical reference are still useful for measuring detector precision/recall.

The current fitter assumes a near top-down image with the known board
orientation (column 1 on the right), mild rotation/skew, and approximately
affine geometry. It is not yet a general perspective rectifier or lens
distortion corrector. A future camera pipeline will need board localization
and potentially a homography before this stage.

## Manual calibration fallback

The previous manually anchored affine calibration remains available for
debugging and controlled experiments. Choose at least four visible hole
centres for each terminal bank, ideally spread across its corners, and record
their image pixel positions and logical (column, row-index) positions.
Row index is 0–4 within each bank (A/F = 0, B/G = 1, and so on).

    from breadboard_buddy.recog.board_recog import (
        BoardCalibration, GridAnchor, NodeMapper
    )

    upper = (
        GridAnchor(image_x=..., image_y=..., column=1, row_index=0),
        GridAnchor(image_x=..., image_y=..., column=63, row_index=0),
        GridAnchor(image_x=..., image_y=..., column=1, row_index=4),
        GridAnchor(image_x=..., image_y=..., column=63, row_index=4),
    )
    lower = (
        GridAnchor(image_x=..., image_y=..., column=1, row_index=0),
        GridAnchor(image_x=..., image_y=..., column=63, row_index=0),
        GridAnchor(image_x=..., image_y=..., column=1, row_index=4),
        GridAnchor(image_x=..., image_y=..., column=63, row_index=4),
    )
    calibration = BoardCalibration.from_anchors(upper, lower)
    mapper = NodeMapper(calibration)

The affine transform handles translation, rotation, scale, and skew. It does
not model strong perspective or lens distortion.
