import cv2

def test_cameras():
    available_cameras = []
    for i in range(5):
        print(f"Testing camera index {i}...")
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"Camera index {i} is working (Resolution: {frame.shape[1]}x{frame.shape[0]})")
                available_cameras.append(i)
            else:
                print(f"Camera index {i} opened but failed to read frame.")
            cap.release()
        else:
            print(f"Camera index {i} is not available.")
            
        print(f"Testing camera index {i} without DSHOW...")
        cap2 = cv2.VideoCapture(i)
        if cap2.isOpened():
            ret2, frame2 = cap2.read()
            if ret2:
                print(f"Camera index {i} without DSHOW is working.")
            else:
                print(f"Camera index {i} without DSHOW opened but failed to read frame.")
            cap2.release()
            
    return available_cameras

if __name__ == "__main__":
    print(f"Available working cameras: {test_cameras()}")
