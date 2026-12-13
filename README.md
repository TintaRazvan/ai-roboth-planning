# AI-Based Robot Path Planning

Planificarea traseului unui robot într-un mediu 2D cu obstacole, folosind o rețea neuronală convoluțională de tip **U-Net** antrenată pe trasee generate cu algoritmul **A\***.

Proiect realizat pentru cursul *Sisteme Bazate pe Cunoaștere*.

📄 **Prezentarea proiectului:** [`AI-Based_Robot_Path_Planning.pdf`](AI-Based_Robot_Path_Planning.pdf)

## Descriere

Metodele clasice de planificare (de exemplu A\*) trebuie să ruleze o căutare pentru fiecare hartă nouă. Aici problema este tratată ca o **segmentare binară**: modelul primește o hartă RGB (obstacole, Start, Goal) și prezice direct o mască de probabilități a traseului dintre Start și Goal, fără a rula un algoritm de căutare la inferență.

## Cum funcționează

1. **Dataset sintetic** – 1000 de hărți 2D de 64×64, cu obstacole aleatoare și puncte Start/Goal aleatoare. Traseul corect (label) este generat cu A\*, deci există mereu un drum valid.
2. **Pre-procesare** – imaginile RGB sunt convertite în tensori PyTorch normalizați în [0,1]; label-urile devin măști binare, încărcate în batch-uri cu `DataLoader`.
3. **Model (U-Net)** – encoder (3 niveluri, 32→64→128 filtre) care extrage trăsături spațiale, un bottleneck (256 filtre) care învață structura globală, și un decoder cu conexiuni *skip* care reconstruiește traseul. Ieșirea este o hartă de probabilități.
4. **Antrenare** – funcție de pierdere combinată: Binary Cross-Entropy (cu `pos_weight`) + Dice Loss, plus o **penalizare de coliziune** care descurajează predicția traseului peste obstacole. Optimizator Adam.
5. **Generarea traseului** – harta de probabilități este binarizată (prag 0.5) și suprapusă peste hartă.

## Rezultate

Evaluare pe 100 de hărți:

| Metrică | Valoare |
|---|---|
| Rata de succes (Goal atins) | **78.2%** |
| Drumuri perfecte (fără coliziuni) | **71.4%** |
| Eficiența traseului (vs A\*) | **85.0%** |
| Media pixelilor în coliziune / hartă | **2.4 px** |
| Timp mediu de inferență | **37.8 ms / hartă** |

### Exemplu vizual

| Harta inițială | Start / Goal | Rezultat final |
|---|---|---|
| ![](dataset/presentation/0_1_initial_map.png) | ![](dataset/presentation/0_2_start_goal.png) | ![](dataset/presentation/0_3_final_result.png) |

## Structura proiectului

```
├── generate_dataset.py                 # generează hărțile, label-urile (A*) și vizualizările
├── path_planning_cnn.pth               # model antrenat
├── requirements.txt
├── AI-Based_Robot_Path_Planning.pdf    # prezentarea proiectului
├── dataset/                            # hărți, label-uri și exemple de rezultate
└── src/
    ├── model.py                        # arhitectura U-Net
    ├── dataset.py                      # Dataset / DataLoader
    ├── train.py                        # antrenare
    ├── evaluate.py                     # evaluare (rată de succes, coliziuni)
    ├── test_model.py, test_batch.py, test_compare.py
    └── visualize.py, export_three_images.py, check_label_overlay.py
```

## Utilizare

```bash
pip install -r requirements.txt

python generate_dataset.py      # 1. generează datasetul
python src/train.py             # 2. antrenează modelul
python src/evaluate.py          # 3. evaluează pe 100 de hărți
```

> Scripturile se rulează din rădăcina proiectului.

## Limitări

- Funcționează doar în **medii statice** (fără obstacole dinamice).
- Optimizat pentru **64×64**; hărțile mai mari necesită reantrenare.
- Rata de succes nu este 100%; unele configurații sunt ambigue sau foarte complexe.
- Performanța depinde de diversitatea datasetului sintetic.

## Direcții viitoare

Extinderea la rezoluții mai mari și la medii dinamice.
