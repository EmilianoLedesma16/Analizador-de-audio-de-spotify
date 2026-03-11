import os
import tensorflow as tf
import pretty_midi
import pandas as pd
from basic_pitch.inference import predict, Model
from basic_pitch import ICASSP_2022_MODEL_PATH

# 1. Configuración de carpetas
AUDIO_DIR = "./audios_prueba"
OUTPUT_DIR = "./resultados"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# 2. Cargar el modelo UNA SOLA VEZ
print("Cargando modelo de Spotify...")
basic_pitch_model = Model(ICASSP_2022_MODEL_PATH)

def procesar_con_notas_musicales():
    archivos = [f for f in os.listdir(AUDIO_DIR) if f.endswith(('.mp3', '.wav'))]
    
    for audio in archivos:
        path_completo = os.path.join(AUDIO_DIR, audio)
        print(f"Analizando: {audio}...")

        # 3. Ejecutar la predicción
        model_output, midi_data, note_events = predict(path_completo, basic_pitch_model)

        # 4. Transformar la lista de notas (Corregido para manejar tuplas)
        lista_final = []
        for nota in note_events:
            # En la versión actual, nota es una tupla: (start_time, end_time, pitch, amplitude, pitch_bend)
            start_time = nota[0]
            end_time = nota[1]
            pitch_midi = int(nota[2]) # El número de la nota
            amplitude = nota[3]
            
            # Convertimos el número MIDI a nombre (ej. C4)
            nombre_musical = pretty_midi.note_number_to_name(pitch_midi)
            
            lista_final.append({
                'start_time': round(start_time, 3),
                'end_time': round(end_time, 3),
                'pitch_midi': pitch_midi,
                'nota_musical': nombre_musical,
                'amplitude': round(amplitude, 2)
            })

        # 5. Guardar el CSV automático
        df = pd.DataFrame(lista_final)
        nombre_base = os.path.splitext(audio)[0]
        df.to_csv(f"{OUTPUT_DIR}/{nombre_base}_analisis.csv", index=False)
        
        # 6. Guardar el MIDI
        midi_data.write(f"{OUTPUT_DIR}/{nombre_base}.mid")
        
        print(f"Finalizado con éxito: {nombre_base}_analisis.csv")

if __name__ == "__main__":
    procesar_con_notas_musicales()