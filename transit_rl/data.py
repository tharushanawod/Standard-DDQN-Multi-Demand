import csv
import json
from pathlib import Path
import networkx as nx
from config import MAX_STOPS, MAX_ROUTES, MIN_STOPS, HOURS_PER_DAY
from transit_rl.actions import has_duplicate_routes


def load_road_network(file_path):
    graph = nx.Graph()
    with open(file_path, newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            u, v = int(row["from_stop"]), int(row["to_stop"])
            time = float(row["travel_time"])
            if time <= 0:
                raise ValueError("Road travel time must be positive.")
            graph.add_edge(u, v, travel_time=time)
    return graph


def load_demand_matrix(file_path):
    with open(file_path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or "stop" not in reader.fieldnames:
            raise ValueError(f"Missing stop header: {file_path}")
        columns = [column for column in reader.fieldnames if column != "stop"]
        demand = {}
        origins = set()
        for row in reader:
            origin = int(row["stop"])
            if origin in origins:
                raise ValueError(f"Duplicate origin: {origin}")
            origins.add(origin)
            for column in columns:
                destination = int(column)
                passengers = int(row[column])
                if passengers < 0:
                    raise ValueError("Negative demand.")
                demand[origin, destination] = passengers
        if origins != set(map(int, columns)):
            raise ValueError(f"OD matrix must be square: {file_path}")
    return demand


def load_hourly_demands(folder):
    return [load_demand_matrix(Path(folder) / f"od_hour_{hour:02d}.csv")
            for hour in range(HOURS_PER_DAY)]


def load_initial_network(path):
    with open(path, encoding="utf-8") as file:
        return tuple(tuple(route) for route in json.load(file)["routes"])


def validate_initial_network(graph, routes):
    if not routes or len(routes) > MAX_ROUTES:
        raise ValueError("Invalid number of routes.")
    for route in routes:
        if not MIN_STOPS <= len(route) <= MAX_STOPS:
            raise ValueError("Invalid route length.")
        if len(route) != len(set(route)):
            raise ValueError("Repeated stops.")
        if any(node not in graph for node in route):
            raise ValueError("Unknown stop in route.")
        if any(not graph.has_edge(u, v) for u, v in zip(route, route[1:])):
            raise ValueError("Invalid route connection.")
    if has_duplicate_routes(routes):
        raise ValueError("Duplicate routes.")


def validate_demands(graph, demands):
    expected = {(u, v) for u in graph for v in graph}
    if any(set(demand) != expected for demand in demands):
        raise ValueError("OD stop IDs must match the road graph.")
