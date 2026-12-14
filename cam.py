import cv2

def cam(cam_n=0, res=(1280, 720), record=False, output="cam.avi"):
    cap = cv2.VideoCapture(cam_n)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, res[0]) # request camera resolution
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, res[1])
    print(f"Camera resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))} (width) x {int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} (height)")
    if record:
        fourcc = cv2.VideoWriter_fourcc(*'XVID')  # select codec (also 'MJPG')
        out = cv2.VideoWriter(output, fourcc, 20.0, (res[0], res[1]))
    while True:
        ret, frame = cap.read() # ret: A boolean that is True if the frame was read successfully.
        if not ret:
            print("Error: Failed to read frame from cam.")
            break
        # frame = cv2.resize(frame, (100, 100))
        # frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) # opencv loads colors in BGR order instead of RGB
        if record:
            out.write(frame)  # Save this frame to the file
        cv2.imshow('Cam', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): # exit if 'q' pressed
            break
    cap.release()
    if record:
        out.release()
    cv2.destroyAllWindows()

cam(cam_n=0, # logitech c505 cam_n=0 = (1280, 720)
    record=True,
    output="output/cam.avi")