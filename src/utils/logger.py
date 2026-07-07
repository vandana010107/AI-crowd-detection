import csv
import os

CSV_FILE = "dataset/crowd_dataset.csv"


def initialize_csv():

    if not os.path.exists(CSV_FILE):

        with open(CSV_FILE, "w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                "Timestamp",
                "People",
                "Density",
                "Average Speed",
                "Direction Chaos",
                "Occupancy",
                "ADCRI",
                "Risk"
            ])


def save_data(
    timestamp,
    people,
    density,
    speed,
    chaos,
    occupancy,
    adcri,
    risk
):

    with open(CSV_FILE, "a", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            timestamp,
            people,
            density,
            speed,
            chaos,
            occupancy,
            adcri,
            risk
        ])