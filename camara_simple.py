import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: No se pudo abrir la cámara")
    exit()

print("Presiona 'q' para salir...")

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("No se pudo recibir el frame. Saliendo...")
        break

    cv2.imshow('Mi Camara', frame)

    if cv2.waitKey(1) == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
