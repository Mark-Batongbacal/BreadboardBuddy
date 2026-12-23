# Breadboard geometry and node mapping

This is the first fixed-reference implementation for the 830-point board in
data/raw/board_recog/topdown_830.jpg. It maps the two terminal banks; it does
not yet detect an arbitrary board in an image.

## Current model

- 63 numbered terminal columns.
- Upper terminal bank: rows A–E. The five holes in each numbered column share
  one electrical node.
- Lower terminal bank: rows F–J. The five holes in each numbered column share
  a different electrical node from the upper bank.
- The centre channel separates the two banks.
- Four 50-hole power rails are represented in the logical profile. Their
  continuity/split points must be verified on the actual board; pass
  rail_breaks=(25,) to BoardProfile.standard_830 for rails split after hole 25.

The first-pass reference calibration uses approximate manually measured outer
hole-centre anchors in the 1280x853 JPEG. Treat these coordinates as a starting
point, not precision measurements. Re-measure the hole centres before using
this calibration for camera input or placement grading.

## Example

Run from the repository root:

    PYTHONPATH=src python -m unittest discover -s tests -v

Use the reference preset:

    from breadboard_buddy.recog.board_recog import NodeMapper

    mapper = NodeMapper.for_reference_board()
    x, y = mapper.hole_center("upper", 12, "A")
    print(mapper.get_node(x=x, y=y))  # TERMINAL_UPPER_12

get_node(x, y) returns None when a point is not sufficiently close to a valid
hole centre. This is intentional: points in the centre channel, between holes,
or outside the terminal field should not be silently assigned to a node.

## Calibrating another image

Pick at least four visible hole centres for each terminal bank, ideally the four
corners of that bank. Record their image pixel positions and their logical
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

The fitted affine transform handles translation, rotation, scale, and skew.
It does not model lens distortion or strong perspective; those belong in a
later camera-calibration / board-detection stage.
