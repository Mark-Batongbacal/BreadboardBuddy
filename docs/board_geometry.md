# Breadboard geometry and node mapping

This is the first fixed-reference implementation for the 830-point board in
`data/raw/board_recog/topdown_830.jpg`. It maps the two terminal banks using
a manually anchored affine calibration. It does not yet detect an arbitrary
board in an image.

## Current model

- 63 numbered terminal columns.
- In this reference photograph, column 1 is on the **right** and column 63 is
  on the **left**. The column number increases right-to-left.
- Upper terminal bank: rows A–E. The five holes in each numbered column share
  one electrical node.
- Lower terminal bank: rows F–J. The five holes in each numbered column share
  a different electrical node from the upper bank.
- The centre channel separates the two banks.
- Four 50-hole power rails are represented in the logical profile. Their
  continuity/split points must be verified on the physical board; pass
  `rail_breaks=(25,)` to `BoardProfile.standard_830` for rails split after hole 25.

## Generate the calibration overlay

Install the image dependency and run from the repository root:

PowerShell:

    python -m pip install -r requirements.txt
    $env:PYTHONPATH = "src"
    python scripts/visualize_board_calibration.py

The script writes:

- `data/processed/board_recog/terminal_grid_overlay.png` — 630 circles showing
  the predicted terminal-hole centres (green upper bank, blue lower bank).
- `data/processed/board_recog/terminal_hole_centers.csv` — one row per hole,
  including bank, row, column, pixel coordinates, and electrical node ID.

The script checks that the input is the original 1280x853 image. Do not resize
or crop the source without creating a matching calibration. The corner anchors
in `BoardCalibration.reference_topdown_830()` are approximate visual readings;
inspect the generated overlay and refine the anchors if the circles do not
land in the centres of the physical holes. The script visualizes the current
model; it does not automatically locate the holes.

## Example node mapping

    from breadboard_buddy.recog.board_recog import NodeMapper

    mapper = NodeMapper.for_reference_board()
    print(mapper.get_node(1218, 310))  # expected: TERMINAL_UPPER_1
    print(mapper.get_node(82, 310))    # expected: TERMINAL_UPPER_63

`get_node(x, y)` returns `None` when a point is not sufficiently close to a
valid hole centre. Points in the centre channel, between holes, or outside the
terminal field should not be silently assigned to a node.

## Calibrating another image

Pick at least four visible hole centres for each terminal bank, ideally the
four corners of that bank. Record their image pixel positions and logical
(column, row-index) positions. Row index is 0–4 within each bank (A/F = 0,
B/G = 1, and so on). Fit the two banks independently:

    from breadboard_buddy.recog.board_recog import BoardCalibration, GridAnchor, NodeMapper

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
not model lens distortion or strong perspective; those belong in a later
camera-calibration / board-detection stage.
