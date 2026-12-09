import numpy as np
import pytest

from public_goods_games import simulate


def test_simulated_subgroup_pgg_fitness_function():
    """
    Tests the expected result of simulated_subgroup_pgg_fitness_function is
    returned."""

    state = np.array([1,0,1,1,0,1])
    d = 2
    players = np.array([1,4])
    r = 4
    contribution_vector = np.array([1,2,3,4,5,6])
    selection_intensity = 0.5

    actual = simulate.subgroup_pgg_fitness_function(state=state, selection_intensity=selection_intensity, r=r, contribution_vector=contribution_vector, d=d, players=players)

    expected = {4:0, 1:0}

    assert actual == expected

def test_moran_transition_probability_for_feasible_transition():
    """
    Tests that moran_transition_probability returns the expected value for a
    feasible transition"""

    source = np.array([1,0,1,0,1])
    target = np.array([0,0,1,0,1])

    r=4
    contribution_vector = np.array([1,2,3,4,5])
    selection_intensity=0.2
    players = np.array([0,3,4])

    actual = simulate.moran_transition_probability(source=source, target=target, selection_intensity=selection_intensity, r=r, players=players, contribution_vector=contribution_vector)

    expected = 0.13333333333333333

    np.testing.assert_almost_equal(actual, expected)

def test_moran_transition_probability_for_infeasible_and_self_transitions():
    """
    Tests that moran_transition_probability returns 0 and None for infeasible
    and self transitions respectively"""

    source = np.array([1,0,1,0,1])
    target = np.array([1,0,0,1,1])

    r=4
    contribution_vector = np.array([1,2,3,4,5])
    selection_intensity=0.2
    players = np.array([0,1])

    actual_self = simulate.moran_transition_probability(source=source, target=source, selection_intensity=selection_intensity, r=r, players=players, contribution_vector=contribution_vector)

    assert actual_self is None

    actual_infeasible = simulate.moran_transition_probability(source=source, target=target, selection_intensity=selection_intensity, r=r, players=players, contribution_vector=contribution_vector)

    assert actual_infeasible == 0

def test_moran_transition_probability_for_outsider_transition():
    """
    Tests that moran_transition_probability returns 0 when a player changes
    which did not play in the previous round's game"""

    source = np.array([1,0,1,0,1])
    target = np.array([1,0,0,0,1])

    r=4
    contribution_vector = np.array([1,2,3,4,5])
    selection_intensity=0.2
    players=[0,1,3]

    actual_self = simulate.moran_transition_probability(source=source, target=target, selection_intensity=selection_intensity, r=r, players=players, contribution_vector=contribution_vector)

    assert actual_self == 0

def test_fermi_transition_probability_for_feasible_transition():
    """
    Tests fermi_transition_probability for a feasible transition where a player
    in the game transitions to the type of another player in the state."""

    source = np.array([1,1,0,0,0])
    target = np.array([1,0,0,0,0])
    r=4
    contribution_vector=np.array([2,4,6,8,10])
    choice_intensity=0.5
    players=np.array([0,1,2,4])

    expected_transition_probability = 0.146799513
    actual_transition_probability = simulate.fermi_transition_probability(source=source, target=target, choice_intensity=choice_intensity, r=r, players=players, contribution_vector=contribution_vector)

    np.testing.assert_almost_equal(actual_transition_probability, expected_transition_probability)

def test_fermi_transition_probability_for_outsider_transition():
    """
    Tests that fermi_transition_probability returns 0 when a player changes
    which did not play in the previous round's game"""

    source = np.array([1,0,1,0,1])
    target = np.array([1,0,0,0,1])

    r=100
    contribution_vector = np.array([1,2,3,4,5])
    choice_intensity=0.2
    players=np.array([0,4])

    actual_self = simulate.fermi_transition_probability(source=source, target=target, choice_intensity=choice_intensity, r=r, players=players, contribution_vector=contribution_vector)

    assert actual_self == 0

def test_fermi_transition_probability_for_infeasible_and_self_transitions():
    """
    Tests that moran_transition_probability returns 0 and None for infeasible
    and self transitions respectively"""

    source = np.array([1,0,1,0,1])
    target = np.array([1,0,0,1,1])

    r=22
    contribution_vector = np.array([1,2,3,4,5])
    choice_intensity=0.3
    players=np.array([1,3])

    actual_self = simulate.fermi_transition_probability(source=source, target=source, choice_intensity=choice_intensity, r=r, players=players, contribution_vector=contribution_vector)

    assert actual_self is None

    actual_infeasible = simulate.fermi_transition_probability(source=source, target=target, choice_intensity=choice_intensity, r=r, players=players, contribution_vector=contribution_vector)

    assert actual_infeasible == 0

def test_wright_fisher_transition_probability_for_feasible_transition():
    """
    Tests that the wright-fisher transition probability function returns the
    expected value for a standard, feasible transition"""

    source = np.array([1,0,1,0,1])
    target = np.array([1,1,1,1,1])

    contribution_vector = np.array([6,7,8,9,10])
    r=2
    selection_intensity=0.1
    mu=0.05
    players=np.array([0,1,3])

    actual_transition_probability = simulate.wright_fisher_transition_probability(source=source, target=target, selection_intensity=selection_intensity, mu=mu, r=r, players=players, contribution_vector=contribution_vector)

    expected_transition_probability = 0.0139816867

    np.testing.assert_almost_equal(actual_transition_probability, expected_transition_probability)

def test_wright_fisher_for_infeasible_and_self_transitions():
    """
    Tests that the wright-fisher process returns the correct values for invalid
    transitions, including transitions where players outside the state change
    action type, transitions away from absorbing states without mutation, and self-transitions"""

    source = np.array([1,0,1,0,1])
    target = np.array([0,1,0,1,0])
    source_extra_action = np.array([1,1,1,1,1])
    target_extra_action = np.array([0,0,0,0,0])

    contribution_vector = np.array([6,7,8,9,10])
    r=2
    selection_intensity=0.1
    mu=0
    players=np.array([2,3])
    players_extra_action=np.array([0,1,2,3,4])

    actual_self = simulate.wright_fisher_transition_probability(source=source, target=source, selection_intensity=selection_intensity, mu=mu, r=r, players=players, contribution_vector=contribution_vector)

    assert actual_self is None

    actual_infeasible = simulate.wright_fisher_transition_probability(source=source, target=target, selection_intensity=selection_intensity, mu=mu, r=r, players=players, contribution_vector=contribution_vector)

    assert actual_infeasible == 0

    actual_extra_action = simulate.wright_fisher_transition_probability(source=source_extra_action, target=target_extra_action, selection_intensity=selection_intensity, mu=mu, r=r, players=players_extra_action, contribution_vector=contribution_vector)

    assert actual_extra_action == 0

def test_introspection_transition_probability_for_feasible_transition_of_cooperator():
    """
    Tests that the introsepction transition probability returns the expected
    value for a transition where a cooperator changes to a defector"""

    source = np.array([1,0,1,1])
    target = np.array([1,0,1,0])

    r=3
    choice_intensity=0.15
    contribution_vector = np.array([8,4,2,5])
    players=np.array([1,3])

    actual = simulate.introspection_transition_probability(source=source, target=target, choice_intensity=choice_intensity, players=players, r=r, contribution_vector=contribution_vector)

    expected = 0.2036667

    np.testing.assert_almost_equal(actual, expected)

def test_introspection_transition_probability_for_feasible_transition_of_defector():
    """
    Tests that the introsepction transition probability returns the expected
    value for a transition where a defector changes to a cooperator"""

    source = np.array([0,0,1,1])
    target = np.array([1,0,1,1])

    r=1
    choice_intensity=0.4
    contribution_vector = np.array([3,1,1,2])
    players = np.array([0,3])

    actual = simulate.introspection_transition_probability(source=source, target=target, choice_intensity=choice_intensity, players=players, r=r, contribution_vector=contribution_vector)

    expected = 0.1771718469

    np.testing.assert_almost_equal(actual, expected)

def test_introsepction_transition_probability_for_infeasible_and_self_transitions():
    """
    Tests that the introspection transition probability function returns the
    expected value for infeasible and self transitions"""

    source = np.array([1,0,1,0,1])
    target = np.array([0,1,0,1,0])

    contribution_vector = np.array([6,7,8,9,10])
    r=2
    choice_intensity=0.1
    players=np.array([0,1,3])

    actual = simulate.introspection_transition_probability(source=source, target=target, choice_intensity=choice_intensity, r=r, contribution_vector=contribution_vector, players=players)

    assert actual == 0

    actual_self = simulate.introspection_transition_probability(source=source, target=source, choice_intensity=choice_intensity, r=r, contribution_vector=contribution_vector, players=players)

    assert actual_self is None

def test_aspiration_transition_probability_for_feasible_transition():
    """
    Tests that the aspiration transition probability is expected for a feasible
    transition"""

    source = np.array([1,0,0,1,1,0])
    target = np.array([1,1,0,1,1,0])

    r=3
    aspiration=5
    choice_intensity=0.3
    contribution_vector = np.array([1,2,3,4,5,6])
    players=np.array([0,1,3,4])

    actual = simulate.aspiration_transition_probability(source=source, target=target, choice_intensity=choice_intensity, aspiration=aspiration, r=r, players=players, contribution_vector=contribution_vector)

    expected = 0.08020532521

    np.testing.assert_almost_equal(actual, expected)

def test_aspiration_transition_probability_for_infeasible_and_self_transitions():
    """
    Tests that the aspiration transition probability function returns the
    expected value for infeasible and self transitions"""

    source = np.array([1,0,1,0,1])
    target = np.array([0,1,0,1,0])
    target_2 = np.array([0,0,1,0,1])

    contribution_vector = np.array([6,7,8,9,10])
    r=2
    choice_intensity=0.1
    aspiration = 2
    players=np.array([0,1,3])
    players_2=np.array([1,2,3])

    actual = simulate.aspiration_transition_probability(source=source, target=target, aspiration=aspiration, choice_intensity=choice_intensity, r=r, contribution_vector=contribution_vector, players=players)

    assert actual == 0

    actual_self = simulate.aspiration_transition_probability(source=source, target=source, aspiration=aspiration, choice_intensity=choice_intensity, r=r, contribution_vector=contribution_vector, players=players)

    assert actual_self is None

    actual_2 = simulate.aspiration_transition_probability(source=source, target=target_2, aspiration=aspiration, choice_intensity=choice_intensity, r=r, contribution_vector=contribution_vector, players=players_2)
    
    assert actual_2 == 0

def test_apply_mutation_probability_for_feasible_mutation():
    """
    Tests that apply_mutation_probability returns the correct value for a
    feasible mutation - a player which played transitioning via mutation"""

    initial_state = np.array([1,0,0,1])
    target_state = np.array([1,0,1,1])
    players = np.array([0,2])
    individual_to_action_mutation_probability = np.full(shape=(4,2), fill_value=0.2)
    transition_probability = 0.1

    expected_transition_probability = 0.16
    actual_transition_probability = simulate.apply_mutation_probability(source=initial_state, target=target_state, players=players, individual_to_action_mutation_probability=individual_to_action_mutation_probability, transition_probability=transition_probability)

    assert actual_transition_probability == expected_transition_probability

def test_apply_mutation_probability_for_infeasible_mutation():
    """
    Tests that apply_mutation_probability returns 0 for an infeasible mutation -
    a player which did not play transitioning via mutation"""

    initial_state = np.array([1,0,0,1])
    target_state = np.array([1,0,0,0])
    players = np.array([0,2])
    individual_to_action_mutation_probability = np.full(shape=(4,2), fill_value=0.2)
    transition_probability = 0

    expected_transition_probability = 0
    actual_transition_probability = simulate.apply_mutation_probability(source=initial_state, target=target_state, players=players, individual_to_action_mutation_probability=individual_to_action_mutation_probability, transition_probability=transition_probability)

    assert actual_transition_probability == expected_transition_probability

def test_apply_mutation_probability_for_multiple_mutations():
    """
    Tests that apply_mutation_probability returns 0 for a system where multiple
    players transition at the same time"""

    initial_state = np.array([1,0,0,1])
    target_state = np.array([1,1,0,0])
    players = np.array([1,3])
    individual_to_action_mutation_probability = np.full(shape=(4,2), fill_value=0.2)
    transition_probability = 0

    expected_transition_probability = 0
    actual_transition_probability = simulate.apply_mutation_probability(source=initial_state, target=target_state, players=players, individual_to_action_mutation_probability=individual_to_action_mutation_probability, transition_probability=transition_probability)

    assert actual_transition_probability == expected_transition_probability


def test_markov_chain_for_single_player_transition():
    """
    Tests that the Markov chains are simulated correctly when one player changes
    at a time (specifically introspection dynamics)"""

    initial_state = np.array([1,0,0])
    number_of_strategies = 2
    fitness_function = simulate.subgroup_pgg_fitness_function
    compute_transition_probability = simulate.introspection_transition_probability
    seed = 27
    iterations = 3
    warmup = 1
    choice_intensity = 2
    individual_to_action_mutation_probability = np.full(shape=(3,2), fill_value=0.01)
    r=3
    d=2
    contribution_vector=np.array([1,2,3])

    actual_states_over_time, actual_state_dict = simulate.markov_chain(
        initial_state=initial_state,
        number_of_strategies=number_of_strategies,
        fitness_function=fitness_function,
        compute_transition_probability=compute_transition_probability,
        seed=seed,
        iterations=iterations,
        warmup=warmup,
        choice_intensity=choice_intensity,
        r=r,
        d=d,
        contribution_vector=contribution_vector,
        individual_to_action_mutation_probability=individual_to_action_mutation_probability
    )

    expected_states_over_time = [(1,0,0), (1,1,0)]
    expected_state_dict = {(1,0,0):1, (1,1,0):1}

    for expected, actual in zip(expected_states_over_time, actual_states_over_time):
        assert expected == actual

    assert actual_state_dict == expected_state_dict

def test_markov_chain_for_extrinsic_transition():
    """
    Tests that the Markov chains are simulated correctly under an extrinsic transition"""

    compute_transition_probability = simulate.fermi_transition_probability
    initial_state = np.array([1,0,0])
    number_of_strategies = 2
    fitness_function = simulate.subgroup_pgg_fitness_function
    seed = 11
    iterations = 3
    warmup = 0
    choice_intensity = 1.5
    r=1.6
    d=2
    contribution_vector=np.array([1,2,3])
    individual_to_action_mutation_probability=np.full(shape=(3,2), fill_value=0.3)

    actual_states_over_time, actual_state_dict = simulate.markov_chain(
        initial_state=initial_state,
        number_of_strategies=number_of_strategies,
        fitness_function=fitness_function,
        compute_transition_probability=compute_transition_probability,
        seed=seed,
        iterations=iterations,
        warmup=warmup,
        choice_intensity=choice_intensity,
        r=r,
        d=d,
        contribution_vector=contribution_vector,
        individual_to_action_mutation_probability=individual_to_action_mutation_probability
    )

    expected_states_over_time = [(1,0,0),(0,0,0), (0,0,0)]
    expected_state_dict = {(1,0,0):1, (0,0,0):2}

    for expected, actual in zip(expected_states_over_time, actual_states_over_time):
        assert expected == actual

    assert actual_state_dict == expected_state_dict

def test_markov_chain_for_multiplayer_transition():
    """
    Tests that the Markov chains are simulated correctly under a transition
    where multiple players transition"""

    compute_transition_probability = simulate.wright_fisher_transition_probability
    initial_state = np.array([1,0,0,1,0])
    number_of_strategies = 2
    fitness_function = simulate.subgroup_pgg_fitness_function
    seed = 120
    iterations = 3
    warmup = 1
    selection_intensity=0.2
    r=1.2
    d=3
    mu=0.15
    contribution_vector=np.array([1,2,3,4,5])

    actual_states_over_time, actual_state_dict = simulate.markov_chain(
        initial_state=initial_state,
        number_of_strategies=number_of_strategies,
        fitness_function=fitness_function,
        compute_transition_probability=compute_transition_probability,
        seed=seed,
        iterations=iterations,
        warmup=warmup,
        selection_intensity=selection_intensity,
        r=r,
        d=d,
        mu=mu,
        contribution_vector=contribution_vector
    )

    expected_states_over_time = [(1,0,0,0,1), (1,0,0,0,1)]
    expected_state_dict = {(1,0,0,0,1):2}

    for expected, actual in zip(expected_states_over_time, actual_states_over_time):
        assert expected == actual

    assert actual_state_dict == expected_state_dict

def test_markov_chain_breaks():
    """
    Tests that a TypeError is raised when a fitness function not accepting
    kwargs is passed to markov_chain"""

    def fitness_function(state):
        return np.array([3 for _ in state])

    compute_transition_probability = simulate.wright_fisher_transition_probability
    initial_state = np.array([1,0,0,1,0])
    number_of_strategies = 2
    seed = 18
    iterations = 3
    warmup = 1
    selection_intensity=0.2
    r=1.2
    d=3
    mu=0.15
    contribution_vector=np.array([1,2,3,4,5])

    with pytest.raises(TypeError):
        simulate.markov_chain(
        initial_state=initial_state,
        number_of_strategies=number_of_strategies,
        fitness_function=fitness_function,
        compute_transition_probability=compute_transition_probability,
        seed=seed,
        iterations=iterations,
        warmup=warmup,
        selection_intensity=selection_intensity,
        r=r,
        d=d,
        mu=mu,
        contribution_vector=contribution_vector
        )

def test_markov_chain_seeding():
    """
    Tests that two different seeds in markov_chain do not produce the same
    results"""

    compute_transition_probability = simulate.moran_transition_probability
    initial_state = np.array([1,0,0,1,0,0,1,0])
    number_of_strategies = 2
    fitness_function = simulate.subgroup_pgg_fitness_function
    seed_1 = 7
    seed_2 = 8
    iterations = 10
    warmup = 1
    selection_intensity=0.2
    r=2.5
    d=4
    contribution_vector=np.array([1,2,3,4,5,6,7,8])
    individual_to_action_mutation_probability=np.full(shape = (8,2), fill_value=0.1)

    _, state_dict_1 = simulate.markov_chain(
        initial_state=initial_state,
        number_of_strategies=number_of_strategies,
        fitness_function=fitness_function,
        compute_transition_probability=compute_transition_probability,
        seed=seed_1,
        iterations=iterations,
        warmup=warmup,
        selection_intensity=selection_intensity,
        r=r,
        d=d,
        individual_to_action_mutation_probability=individual_to_action_mutation_probability,
        contribution_vector=contribution_vector
    )

    _, state_dict_2 = simulate.markov_chain(
            initial_state=initial_state,
            number_of_strategies=number_of_strategies,
            fitness_function=fitness_function,
            compute_transition_probability=compute_transition_probability,
            seed=seed_2,
            iterations=iterations,
            warmup=warmup,
            selection_intensity=selection_intensity,
            r=r,
            d=d,
            individual_to_action_mutation_probability=individual_to_action_mutation_probability,
            contribution_vector=contribution_vector
    )

    assert state_dict_1 != state_dict_2

def record_groups_from_markov_chain(seed):
    """
    Runs a Moran markov chain with a fitness function that records the group of
    players and the state it is given each time it is called. Returns the
    groups and states for each time step."""

    initial_state = np.array([1, 0, 0, 1, 0, 0, 1, 0])
    number_of_strategies = 2
    iterations = 30
    calls_per_time_step = len(initial_state) * (number_of_strategies - 1)

    recorded_calls = []

    def recording_fitness_function(state, players, **kwargs):
        recorded_calls.append((tuple(sorted(players)), tuple(state)))
        return simulate.subgroup_pgg_fitness_function(
            state=state, players=players, **kwargs
        )

    simulate.markov_chain(
        initial_state=initial_state,
        number_of_strategies=number_of_strategies,
        fitness_function=recording_fitness_function,
        compute_transition_probability=simulate.moran_transition_probability,
        seed=seed,
        iterations=iterations,
        warmup=0,
        selection_intensity=0.2,
        r=2.5,
        d=4,
        individual_to_action_mutation_probability=np.full(
            shape=(8, 2), fill_value=0.1
        ),
        contribution_vector=np.array([1, 2, 3, 4, 5, 6, 7, 8]),
    )

    assert len(recorded_calls) == (iterations - 1) * calls_per_time_step

    groups_over_time = []
    states_over_time = []
    for start in range(0, len(recorded_calls), calls_per_time_step):
        calls_in_time_step = recorded_calls[start : start + calls_per_time_step]
        groups_in_time_step = {group for group, _ in calls_in_time_step}
        states_in_time_step = {state for _, state in calls_in_time_step}
        assert len(groups_in_time_step) == 1
        assert len(states_in_time_step) == 1
        groups_over_time.append(groups_in_time_step.pop())
        states_over_time.append(states_in_time_step.pop())

    return groups_over_time, states_over_time


def test_markov_chain_groups_depend_on_seed():
    """
    Tests that the groups drawn in markov_chain are fixed within a time step,
    are the same for the same seed and differ between seeds"""

    groups_for_seed_7, _ = record_groups_from_markov_chain(seed=7)
    groups_for_seed_7_again, _ = record_groups_from_markov_chain(seed=7)
    groups_for_seed_8, _ = record_groups_from_markov_chain(seed=8)

    assert groups_for_seed_7 == groups_for_seed_7_again
    assert groups_for_seed_7 != groups_for_seed_8
    assert all(len(group) == 4 for group in groups_for_seed_7)


def test_markov_chain_redraws_group_when_state_is_revisited():
    """
    Tests that the group is drawn again at every time step, so that returning
    to a state does not reuse the group drawn the first time"""

    groups_over_time, states_over_time = record_groups_from_markov_chain(seed=7)

    state_to_groups = {}
    for group, state in zip(groups_over_time, states_over_time, strict=True):
        state_to_groups.setdefault(state, set()).add(group)

    assert any(len(groups) > 1 for groups in state_to_groups.values())
