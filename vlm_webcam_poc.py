import cv2
import ollama
import threading
import tempfile
import os

desc = "Starting vision model..."
temp_dir = tempfile.gettempdir()
frame_path = os.path.join(temp_dir, "frame.jpg")

# Initialize SmolVLM model (loads once at startup)
smol_model = None
smol_processor = None

def analyse(path: str):
    """Run vision model in a background thread."""
    global desc
    try:
        res = ollama.chat(
            model="llama3.2-vision",
            messages=[{
                "role": "user",
                "content": "Describe the object in the image in a concise manner.",
                "images": [path],
            }],
            stream=False,
        )
        desc = res["message"]["content"]
        print(f"\n[Description] {desc}")
    except Exception as e:
        desc = f"Error: {e}"
        print(f"\n[Error] {e}")

def llama_analyse():
    global desc
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Could not open webcam")
        return

    frame_i = 0
    print("Running. Press 'q' to quit.")

    while True:
        ok, frame = cam.read()
        if not ok:
            break

        # Every N frames, snapshot and analyze asynchronously
        if frame_i % 30 == 0:
            #print(f"[Frame {frame_i}] Capturing and analyzing...")
            cv2.imwrite(frame_path, frame)
            threading.Thread(
                target=analyse, args=(frame_path,), daemon=True
            ).start()

        # Display webcam feed
        display = cv2.resize(frame, (800, 600))
        cv2.rectangle(display, (10, 10), (790, 110), (0, 0, 0), -1)
        cv2.putText(
            display, "VLM webcam",
            (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )

        
        # Wrap description text to fit within the rectangle
        max_width = 760  # Rectangle width minus padding
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 1
        
        words = desc.split()
        lines = []
        current_line = ""
        
        for word in words:
            test_line = current_line + word + " "
            (text_width, _), _ = cv2.getTextSize(test_line, font, font_scale, thickness)
            if text_width <= max_width:
                current_line = test_line
            else:
                if current_line:
                    lines.append(current_line.strip())
                current_line = word + " "
        if current_line:
            lines.append(current_line.strip())
        
        # Display up to 3 lines
        y_offset = 60
        for i, line in enumerate(lines[:3]):
            cv2.putText(
                display, line,
                (20, y_offset + i * 25), font, font_scale, (255, 255, 255), thickness
            )

        cv2.imshow("VLM webcam", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_i += 1

    cam.release()
    cv2.destroyAllWindows()

def main():
    llama_analyse()
    #analyse_smolvlm()


if __name__ == "__main__":
    main()

