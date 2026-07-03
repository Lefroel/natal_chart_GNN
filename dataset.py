import os
import torch
import pandas as pd
import numpy as np
from torch_geometric.data import InMemoryDataset, Data
from utils import calculate_angular_distance, get_aspect_type

# =============================================================================
# CONFIGURATION
# =============================================================================
SHUFFLE_TEST = False   # Set to True to randomize planetary positions (validation test)
TRACK_BIRTH_YEAR = False  # Set to True to store birth year for leakage analysis
ORB = 8.0
# =============================================================================

# Mapping CSV columns to Node IDs (0-11)
NODE_COLUMNS = [
    'sun_longitude', 'moon_longitude', 'mercury_longitude', 'venus_longitude',
    'mars_longitude', 'jupiter_longitude', 'saturn_longitude', 'uranus_longitude',
    'neptune_longitude', 'pluto_longitude', 'asc_longitude', 'mc_longitude'
]

HOUSE_COLUMNS = [
    'sun_house', 'moon_house', 'mercury_house', 'venus_house',
    'mars_house', 'jupiter_house', 'saturn_house', 'uranus_house',
    'neptune_house', 'pluto_house', 'asc_house', 'mc_house'
]


class NatalChartDataset(InMemoryDataset):
    def __init__(self, root, csv_path, transform=None, pre_transform=None):
        self.csv_path = csv_path
        super().__init__(root, transform, pre_transform)

        try:
            self.data, self.slices = torch.load(
                self.processed_paths[0],
                weights_only=False,
                map_location='cpu'
            )
        except TypeError:
            self.data, self.slices = torch.load(
                self.processed_paths[0],
                map_location='cpu'
            )

    @property
    def raw_file_names(self):
        return [os.path.basename(self.csv_path)]

    @property
    def processed_file_names(self):
        suffix = "_shuffled" if SHUFFLE_TEST else ""
        return [f'natal_charts{suffix}.pt']

    def process(self):
        print(f"Loading data from {self.csv_path}...")
        df = pd.read_csv(self.csv_path)

        # Drop rows with missing critical longitude data
        df = df.dropna(subset=NODE_COLUMNS)

        # =====================================================================
        # SHUFFLE TEST LOGIC
        # =====================================================================
        if SHUFFLE_TEST:
            print("⚠️  RUNNING SHUFFLE TEST – Planetary positions will be randomized")
            print("   This breaks astrological meaning while keeping demographics intact")

            for col in NODE_COLUMNS:
                if col in df.columns:
                    df[col] = np.random.permutation(df[col].values)

            for col in HOUSE_COLUMNS:
                if col in df.columns:
                    df[col] = np.random.permutation(df[col].values)

            print("   ✓ Longitudes and Houses shuffled")
        else:
            print("✓ Running normal training (astrological positions intact)")

        # =====================================================================
        # BIRTH YEAR TRACKING
        # =====================================================================
        if TRACK_BIRTH_YEAR and 'birth_date' in df.columns:
            df['birth_year'] = pd.to_datetime(
                df['birth_date'], errors='coerce'
            ).dt.year
            print(
                f"✓ Birth year extracted for leakage analysis "
                f"(range: {df['birth_year'].min():.0f}–{df['birth_year'].max():.0f})"
            )

        data_list = []
        actor_count = 0
        non_actor_count = 0

        for idx, row in df.iterrows():
            # 1. Node Features
            node_features = []
            longitudes = []

            place_lat = np.radians(row['latitude']) if pd.notna(row.get('latitude')) else 0.0
            place_lon = np.radians(row['longitude']) if pd.notna(row.get('longitude')) else 0.0

            sin_lat = np.sin(place_lat)
            cos_lat = np.cos(place_lat)

            for i in range(12):
                long_col = NODE_COLUMNS[i]
                longitude = float(row[long_col])
                longitudes.append(longitude)

                rad_long = np.radians(longitude)
                sin_long = np.sin(rad_long)
                cos_long = np.cos(rad_long)

                node_features.append([sin_long, cos_long, sin_lat, cos_lat])

            x = torch.tensor(node_features, dtype=torch.float)
            planet_ids = torch.arange(0, 12, dtype=torch.long)
            house_ids = torch.tensor(
                [
                    int(row[HOUSE_COLUMNS[i]])
                    if pd.notna(row.get(HOUSE_COLUMNS[i]))
                    else 1
                    for i in range(12)
                ],
                dtype=torch.long,
            )

            # 2. Edge Construction (Dynamic Aspects)
            edge_indices = []
            edge_attrs = []

            for i in range(12):
                for j in range(i + 1, 12):
                    dist = calculate_angular_distance(longitudes[i], longitudes[j])
                    aspect_type = get_aspect_type(dist, orb=ORB)

                    if aspect_type > 0:
                        edge_indices.append([i, j])
                        edge_indices.append([j, i])
                        edge_attrs.append(aspect_type)
                        edge_attrs.append(aspect_type)

            if edge_indices:
                edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
                edge_attr = torch.tensor(edge_attrs, dtype=torch.long).unsqueeze(1)
            else:
                edge_index = torch.zeros((2, 0), dtype=torch.long)
                edge_attr = torch.zeros((0, 1), dtype=torch.long)

            # 3. Binary Label: Actor / Not Actor
            category_str = str(row.get('category', ''))
            is_actor = 1.0 if 'Actor/ Actress' in category_str else 0.0
            y = torch.tensor([is_actor], dtype=torch.float)

            if is_actor:
                actor_count += 1
            else:
                non_actor_count += 1

            # 4. Birth Year (optional)
            birth_year = None
            if TRACK_BIRTH_YEAR and 'birth_year' in df.columns:
                birth_year = row.get('birth_year')
                if pd.isna(birth_year):
                    birth_year = 0

            data = Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                planet_ids=planet_ids,
                house_ids=house_ids,
                y=y,
                num_nodes=12,
                chart_id=idx,
                birth_year=birth_year if birth_year else 0,
            )
            data_list.append(data)

        print(f"Processed {len(data_list)} charts.")
        print(f"   Actors: {actor_count}  ({100 * actor_count / len(data_list):.1f}%)")
        print(f"   Non‑actors: {non_actor_count}  ({100 * non_actor_count / len(data_list):.1f}%)")

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
        print(f"✓ Saved processed dataset to {self.processed_paths[0]}")