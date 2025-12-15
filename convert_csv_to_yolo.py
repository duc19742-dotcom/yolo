import os
import csv
import shutil

ROOT_DIR = "."  # thư mục hiện tại
SPLITS = ["train", "valid", "test"]  # 3 tập dữ liệu

# Thư mục output chuẩn YOLO
OUT_IMAGES_DIR = os.path.join(ROOT_DIR, "dataset", "images")
OUT_LABELS_DIR = os.path.join(ROOT_DIR, "dataset", "labels")


def convert_split(split_name: str):
    csv_path = os.path.join(ROOT_DIR, split_name,split_name, "_annotations.csv")
    img_dir = os.path.join(ROOT_DIR, split_name, split_name)

    if not os.path.exists(csv_path):
        print(f"[{split_name}] Không thấy {csv_path}, bỏ qua.")
        return

    out_img_dir = os.path.join(OUT_IMAGES_DIR, split_name)
    out_lbl_dir = os.path.join(OUT_LABELS_DIR, split_name)
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    print(f"[{split_name}] Đang đọc: {csv_path}")

    used_images = set()

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames
        print(f"[{split_name}] Cột CSV: {cols}")

        for row in reader:
            filename = row["filename"]
            width = float(row["width"])
            height = float(row["height"])
            xmin = float(row["xmin"])
            ymin = float(row["ymin"])
            xmax = float(row["xmax"])
            ymax = float(row["ymax"])

            x_center = ((xmin + xmax) / 2.0) / width
            y_center = ((ymin + ymax) / 2.0) / height
            bbox_width = (xmax - xmin) / width
            bbox_height = (ymax - ymin) / height

            class_id = 0

            src_img_path = os.path.join(img_dir, filename)
            if not os.path.exists(src_img_path):
                continue

            dst_img_path = os.path.join(out_img_dir, filename)
            if filename not in used_images:
                shutil.copy2(src_img_path, dst_img_path)
                used_images.add(filename)

            label_filename = os.path.splitext(filename)[0] + ".txt"
            dst_lbl_path = os.path.join(out_lbl_dir, label_filename)

            with open(dst_lbl_path, "a", encoding="utf-8") as lf:
                lf.write(
                    f"{class_id} {x_center:.6f} {y_center:.6f} {bbox_width:.6f} {bbox_height:.6f}\n"
                )

    print(f"[{split_name}] Xong! Ảnh ở {out_img_dir}, label ở {out_lbl_dir}")


def main():
    for split in SPLITS:
        convert_split(split)

    print("\n=== HOÀN TẤT CONVERT CSV → YOLO ===")
    print("dataset/images/train, valid, test")
    print("dataset/labels/train, valid, test")


if __name__ == "__main__":
    main()
