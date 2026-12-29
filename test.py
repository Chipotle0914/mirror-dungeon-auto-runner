import pyautogui
import time

point1 = (0.5961, 0.6361)
point2 = (0.9898, 0.9806)

sw, sh = pyautogui.size()

pyautogui.moveTo(
    int(point1[0] * sw),
    int(point1[1] * sh),
    duration=0.2
)

time.sleep(1)

pyautogui.moveTo(
    int(point2[0] * sw),
    int(point2[1] * sh),
    duration=0.2
)