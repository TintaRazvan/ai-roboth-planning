import cv2
import numpy as np

img = cv2.imread("dataset/inputs_color/0.png")
cv2.imshow("Input color", img)
cv2.waitKey(0)

cv2.destroyAllWindows()
