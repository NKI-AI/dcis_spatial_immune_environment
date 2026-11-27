import argparse
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)


def get_cell_type_mapping():
    """Default cell type mapping for histoplus output"""
    return {
        "Fibroblasts": 0,
        "Cancer cell": 1,
        "Lymphocytes": 2,
        "Macrophages": 3,
        "Endothelial": 4,
        "Endothelial Cell": 4,
        "Epithelial": 5,
        "Plasma": 6,
        "Plasmocytes": 6,
        "Neutrophils": 7,
        "Red blood cell": 8,
        "Muscle Cell": 9,
        "Apoptotic Body": 10,
        "Eosinophils": 11,
        "Minor Stromal Cell": 12,
        "Mitotic Figures": 13,
    }


def is_histoplus_format(data):
    """Check if the JSON data is in histoplus format"""
    if not isinstance(data, dict):
        return False
    if "cell_masks" not in data:
        return False
    cell_masks = data.get("cell_masks")
    if not isinstance(cell_masks, list) or len(cell_masks) == 0:
        return False
    # Check if first tile has expected structure
    tile = cell_masks[0]
    return isinstance(tile, dict) and "x" in tile and "y" in tile and "masks" in tile


def convert_histoplus_to_centroid(histoplus_data, cell_type_mapping):
    """
    Convert histoplus format to centroid format.

    Histoplus input format:
    {
        "cell_masks": [
            {
                "x": tile_x_offset,
                "y": tile_y_offset,
                "masks": [
                    {"cell_type": "...", "centroid": [x, y]},
                    ...
                ]
            },
            ...
        ]
    }

    Centroid output format (class_inst.json):
    {
        instance_id: [class_id, (y, x)],
        ...
    }
    """
    centroid_data = {}
    instance_id = 0

    for tile in histoplus_data.get("cell_masks", []):
        tile_x_offset = tile.get("x", 0) * tile.get("width", 0)
        tile_y_offset = tile.get("y", 0) * tile.get("height", 0)

        for mask in tile.get("masks", []):
            cell_type = mask.get("cell_type")
            centroid = mask.get("centroid")
            confidence = mask.get("confidence")

            if cell_type is None or centroid is None or confidence is None or confidence < 0.95:
                continue

            # Convert cell type to numeric ID
            if cell_type not in cell_type_mapping:
                logging.warning(f"Unknown cell type: {cell_type}, skipping")
                continue

            class_id = cell_type_mapping[cell_type]

            # Calculate absolute coordinates.
            #
            # NOTE: tile "x"/"y" indices are 0-based (see histoplus's own
            # `assign_cells_back_to_original_tiling`, which derives them via
            # `centroid // tile_size` floor division and uses that directly,
            # with no +1). This function used to subtract 1 here, which
            # silently shifted every cell by one full tile width/height --
            # confirmed empirically via cross-correlation against the raw
            # slide image on two independent slides (both converged on
            # exactly a (224, 224) px offset, i.e. one tile).
            abs_x = centroid[0] + tile_x_offset
            abs_y = centroid[1] + tile_y_offset

            # Store as [class_id, (y, x)] to match the centroid format
            centroid_data[str(instance_id)] = [class_id, (abs_y, abs_x)]
            instance_id += 1

    return centroid_data


def main():
    parser = argparse.ArgumentParser(
        description="Convert HistoPLUS JSON files to centroid files, keeping cells with "
        "confidence >= 0.95"
    )
    parser.add_argument(
        "input_dir", type=str, help="Input directory containing histoplus JSON files"
    )
    parser.add_argument(
        "output_dir", type=str, help="Output directory for converted centroid JSON files"
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists() or not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    cell_type_mapping = get_cell_type_mapping()

    # Find all JSON files
    json_files = sorted(input_dir.rglob("*.json"))
    print(f"Found {len(json_files)} JSON files")

    converted_count = 0
    skipped_count = 0

    for json_file in json_files:
        try:
            with open(json_file) as f:
                data = json.load(f)

            if not is_histoplus_format(data):
                print(f"Skipping {json_file.relative_to(input_dir)} - not histoplus format")
                skipped_count += 1
                continue

            # Convert to centroid format
            centroid_data = convert_histoplus_to_centroid(data, cell_type_mapping)

            # Preserve relative directory structure, but save as class_inst.json
            relative_path = json_file.relative_to(input_dir)
            output_path = output_dir / relative_path.parent / "class_inst.json"
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Write output
            with open(output_path, "w") as f:
                json.dump(centroid_data, f, indent=2)

            print(
                f"Converted {relative_path} → {relative_path.parent}/class_inst.json ({len(centroid_data)} cells)"
            )
            converted_count += 1

        except json.JSONDecodeError as e:
            print(f"Error reading JSON {json_file.relative_to(input_dir)}: {e}")
            skipped_count += 1
        except Exception as e:
            print(f"Error processing {json_file.relative_to(input_dir)}: {e}")
            skipped_count += 1

    print(f"\nConversion complete: {converted_count} files converted, {skipped_count} skipped")


if __name__ == "__main__":
    main()
