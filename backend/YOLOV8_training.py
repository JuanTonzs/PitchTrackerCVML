"""
Train a YOLO26s model to detect a baseball.
"""
from ultralytics import YOLO

def main():
    model = YOLO("./runs/detect/baseball_runs/baseball_yolo26s_v2/weights/last.pt")   # use your actual run folder name


    # # Use if training had already been done
    model.train(resume=True)


    # Keep save period at 5 because this is gonna take forever to finish

    # model.train(
    #     data="./baseball/data.yaml",
    #     epochs=100,
    #     imgsz=1280,
    #     batch=4,              # 8 may run out of GPU memory on an 8 GB card
    #     workers=0,            # no worker processes: avoids the Windows crash
    #     patience=20,
    #     device=0,
    #     project="./baseball_runs",
    #     name="baseball_yolo26s_v2",
    #     save_period=10,
    #     optimizer="AdamW",
    #     lr0=0.0005,
    #     warmup_epochs=1
    # )

if __name__ == "__main__":
    main()