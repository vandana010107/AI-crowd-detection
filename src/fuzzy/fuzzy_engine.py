import skfuzzy as fuzz
from skfuzzy import control as ctrl

# -------------------------
# Input Variables
# -------------------------

density = ctrl.Antecedent(range(0, 101, 1), 'density')
speed = ctrl.Antecedent(range(0, 21, 1), 'speed')
chaos = ctrl.Antecedent(range(0, 101, 1), 'chaos')
occupancy = ctrl.Antecedent(range(0,101,1), 'occupancy')
# -------------------------
# Output Variable
# -------------------------

risk = ctrl.Consequent(range(0, 101, 1), 'risk')

# -------------------------
# Membership Functions
# -------------------------

density['low'] = fuzz.trimf(density.universe, [0, 0, 30])
density['medium'] = fuzz.trimf(density.universe, [20, 50, 80])
density['high'] = fuzz.trimf(density.universe, [60, 100, 100])
occupancy['low'] = fuzz.trimf(
    occupancy.universe,
    [0,0,30]
)

speed['slow'] = fuzz.trimf(speed.universe, [0, 0, 6])
speed['normal'] = fuzz.trimf(speed.universe, [4, 10, 16])
speed['fast'] = fuzz.trimf(speed.universe, [12, 20, 20])
occupancy['medium'] = fuzz.trimf(
    occupancy.universe,
    [20,50,80]
)

chaos['low'] = fuzz.trimf(chaos.universe, [0, 0, 30])
chaos['medium'] = fuzz.trimf(chaos.universe, [20, 50, 80])
chaos['high'] = fuzz.trimf(chaos.universe, [60, 100, 100])
occupancy['high'] = fuzz.trimf(
    occupancy.universe,
    [60,100,100]
)

risk['safe'] = fuzz.trimf(risk.universe, [0, 0, 35])
risk['warning'] = fuzz.trimf(risk.universe, [25, 50, 75])
risk['danger'] = fuzz.trimf(risk.universe, [60, 100, 100])

# -------------------------
# Rules
# -------------------------
rule1 = ctrl.Rule(

    density['low'] &
    speed['slow'] &
    chaos['low'] &
    occupancy['low'],

    risk['safe']
)

rule2 = ctrl.Rule(

    density['medium'] |
    speed['normal'] |
    chaos['medium'] |
    occupancy['medium'],

    risk['warning']
)

rule3 = ctrl.Rule(

    density['high'] |
    speed['fast'] |
    chaos['high'] |
    occupancy['high'],

    risk['danger']
)

system = ctrl.ControlSystem([rule1, rule2, rule3])

simulator = ctrl.ControlSystemSimulation(system)


def calculate_adcri(
    density_value,
    speed_value,
    chaos_value,
    occupancy_value
):

    simulator.input['density'] = density_value
    simulator.input['speed'] = speed_value
    simulator.input['chaos'] = chaos_value
    simulator.input['occupancy'] = occupancy_value

    simulator.compute()

    return simulator.output['risk']