import math
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import numpy as np

#Lineas entre nodos de la mano
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), 
    (0, 5), (5, 6), (6, 7), (7, 8), 
    (0, 9), (9, 10), (10, 11), (11, 12), 
    (0, 13), (13, 14), (14, 15), (15, 16), 
    (0, 17), (17, 18), (18, 19), (19, 20),  
    (5, 9), (9, 13), (13, 17)  
]

#Cargar opciones base
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,  # Número máximo de manos a detectar
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

#Detector de mediapipe
detector = vision.HandLandmarker.create_from_options(options)


#Dibujar nodos y aristas
def draw_landmarks(image, landmarks):
    h,w,c = image.shape 

    for connection in HAND_CONNECTIONS:
        start_idx = connection[0]
        end_idx = connection[1]
        
        start_point = landmarks[start_idx]
        end_point = landmarks[end_idx]
        
        start_x = int(start_point.x * w)
        start_y = int(start_point.y * h)
        end_x = int(end_point.x * w)
        end_y = int(end_point.y * h)
        
        cv2.line(image, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)

    for idx,landmark in enumerate(landmarks):
        x = int(landmark.x * w)
        y = int(landmark.y * h)
        cv2.circle(image, (x, y), 5, (0, 0, 255), -1)
        # cv2.putText(image, str(idx), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

def count_fingers(image,landmarks):
    h,w,c = image.shape 
    
    fingers_up = []
    
    wrist = landmarks[0]
    index_mcp = landmarks[5]  
    pinky_mcp = landmarks[17]  
    
    #Punto medio de las bases de los dedos
    palm_x = (index_mcp.x + pinky_mcp.x) / 2
    palm_y = (index_mcp.y + pinky_mcp.y) / 2

    #Vector de la palma hacia los dedos
    palm_vector = (palm_x - wrist.x, palm_y - wrist.y)
    
    #Normalizar el vector de la palma
    palm_length = math.sqrt(palm_vector[0]**2 + palm_vector[1]**2)
    if palm_length == 0:
        return [0, 0, 0, 0, 0], 0
    palm_unit = (palm_vector[0] / palm_length, palm_vector[1] / palm_length)
    
    #Pulgar
    thumb_tip = landmarks[4]
    thumb_mcp = landmarks[2]
    
    #centro de la palma
    center_x = (landmarks[5].x + landmarks[9].x + landmarks[13].x + landmarks[17].x) / 4
    center_y = (landmarks[5].y + landmarks[9].y + landmarks[13].y + landmarks[17].y) / 4
    cv2.circle(image, (int(center_x * w), int(center_y * h)), 5, (0, 255, 0), -1)
    
    #Distancia de la punta del pulgar al centro
    dist_tip_to_center = math.sqrt((thumb_tip.x - center_x)**2 + (thumb_tip.y - center_y)**2)
    
    #Distancia de la base del pulgar al centro
    dist_base_to_center = math.sqrt((thumb_mcp.x - center_x)**2 + (thumb_mcp.y - center_y)**2)
    
    #Pulgar levantado si la punta está más lejos del centro que la base
    fingers_up.append(1 if dist_tip_to_center > dist_base_to_center else 0)
    
    #OTROS DEDOS - comparar con la dirección de la palma
    finger_data = [
        (8, 6, 5),    #Índice: punta, pip, mcp
        (12, 10, 9),  #Medio
        (16, 14, 13), #Anular
        (20, 18, 17)  #Meñique
    ]
    
    for tip_id, pip_id, mcp_id in finger_data:
        tip = landmarks[tip_id]
        mcp = landmarks[mcp_id]
        
        #Vector del dedo (de base a punta)
        finger_vector = (tip.x - mcp.x, tip.y - mcp.y)
        
        #Producto punto con la dirección de la palma
        dot_product = finger_vector[0] * palm_unit[0] + finger_vector[1] * palm_unit[1]
        
        #Si el vector del dedo apunta en la misma dirección que la palma, está levantado
        fingers_up.append(1 if dot_product > 0.1 else 0)
    
    #Notacion base 32 para saber que dedos estan levantados y cuales no
    sum_up = 0
    for i in range(len(fingers_up)):
        sum_up += fingers_up[i]*2**i
    
    return sum_up


#Inicializar camara
cap = cv2.VideoCapture(1)

h,w,_ = cap.read()[1].shape
prev_x, prev_y = None,None
canvas = np.zeros((h,w,3), dtype=np.uint8)

while cap.isOpened():
    #cv2.VideoCapture().read() devuelve un boolean y el frame
    success, image = cap.read()
    if not success:
        break
    
    image = cv2.flip(image,1)

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    detection_result = detector.detect(mp_image)

    if detection_result.hand_landmarks:
        for i, hand_landmarks in enumerate(detection_result.hand_landmarks):
            total_fingers = 0

            if detection_result.handedness and i < len(detection_result.handedness):
                hand_label = detection_result.handedness[i][0].category_name
                total_fingers = count_fingers(image,hand_landmarks)
                
                # Mostrar contador grande de dedos
                wrist = hand_landmarks[0]
                text_x = int(wrist.x * w)
                text_y = int(wrist.y * h) - 30
                
                cv2.putText(image, str(total_fingers), (text_x, text_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 0), 5)
    
            hand_label = detection_result.handedness[i][0].category_name
            if hand_label == "Right":
                draw_landmarks(image, hand_landmarks)
            else:
                if total_fingers == 2:
                    if prev_x is not None and prev_y is not None:
                        cv2.line(canvas, (prev_x, prev_y), (int(hand_landmarks[8].x * w), int(hand_landmarks[8].y * h)), (0, 255, 0,255), 5)
                    prev_x, prev_y = int(hand_landmarks[8].x * w), int(hand_landmarks[8].y * h)
                elif total_fingers == 31:
                    canvas = np.zeros((h,w,3), dtype=np.uint8)
                else:
                    prev_x, prev_y = None, None
                cv2.circle(image, (int(hand_landmarks[8].x * w), int(hand_landmarks[8].y * h)), 10, (255, 0, 0), -1)
                    
    # image = cv2.flip(image,1)

    num_hands = len(detection_result.hand_landmarks) if detection_result.hand_landmarks else 0
    cv2.putText(image, f'Manos detectadas: {num_hands}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    

    if detection_result.handedness:
        y_pos = 70
        for i, handedness in enumerate(detection_result.handedness):
            hand_label = handedness[0].category_name
            hand_score = handedness[0].score
            text = f'Mano {i+1}: {"Right" if hand_label == "Left" else "Left"} ({hand_score:.2f})'
            cv2.putText(image, text, (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            y_pos += 30
    
    combined = image.copy()
    mask = np.any(canvas != [0, 0, 0], axis=-1)
    combined[mask] = canvas[mask]

    cv2.imshow('Detector de Manos - Nueva API', combined)
    

    if cv2.waitKey(1) == ord('q'):
        break

# Liberar recursos
cap.release()
cv2.destroyAllWindows()
detector.close()