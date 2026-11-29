import collections

import ludics
import numpy as np


def generator_for(seed, stream=1):
    """
    Returns a generator for one named stream of a seed.

    Seeding the global generator inside each function makes the draws of
    different functions share a stream. With the same seed the choice
    intensities come out as the very same numbers as the first entries of the
    selection intensities, and the costs are drawn from that stream too. Giving
    each quantity its own stream keeps them independent of one another while the
    seed still fixes all of them.

    Parameters
    ----------
    seed: int, the seed of the population

    stream: int, which quantity is being drawn

    returns
    -------
    numpy.random.Generator: the generator of that quantity"""

    return np.random.default_rng(np.random.SeedSequence([seed, stream]))

def subgroup_pgg_fitness_function(state, r, contribution_vector, d, generator, **kwargs):
    """
    Returns a payoff by actually simulating (realising) the subgroup and having
    players within the subgroup. Sets the fitness of players which do not
    participate to 0.
    
    Parameters
    ----------

    state: numpy.array, the state where 1 is C and 0 is D
     
    r: float, the return on investment

    contribution_vector: numpy.array, the contribution of each player

    d: int, the group size. Must be less than or equal to N

    generator: numpy.random.generator, the generator of the random selection

    returns
    -------
    numpy.array, the payoff of each player in the game
    """
    game_indices = generator.choice(len(state), d, replace=False)

    total_contribution = r/d * np.sum(np.array([contribution_vector[index]*state[index] for index in game_indices]))

    player_to_fitness = {index:total_contribution - contribution_vector[index]*state[index] for index in game_indices}

    return player_to_fitness

@ludics.changes_one_individual
def moran_transition_probability(source, target, selection_intensity, fitness_function=subgroup_pgg_fitness_function, **kwargs):
    """
    Returns the probability of transitioning between two states by the Moran
    process when only players in the subgame can change action type
    
    Parameters
    ----------
    source: numpy.array, the state being transitioned away from
    
    target: numpy.array, the state being transitioned to
    
    selection_intensity: float, the selection intensity of the dynamic

    fitness_function: func, the fitness function
    
    return
    ------
    float, the probability of transitioning between two states"""

    different_indices = np.where(source!=target)[0]
    if len(different_indices) > 1:
        return 0
    elif len(different_indices) == 0:
        return None

    player_to_fitness = fitness_function(state=source, **kwargs)
    index_of_difference = different_indices[0]

    if index_of_difference not in player_to_fitness:
        return 0

    numerator = sum(1 - selection_intensity + selection_intensity * j for i,j in player_to_fitness.items() if source[i] == target[index_of_difference])
    denominator = sum(1 - selection_intensity + selection_intensity * j for j in player_to_fitness.values())
    if denominator == 0 or not np.isfinite(denominator) or not np.isfinite(numerator):
        raise ValueError(
        "Invalid value in transition probability calculation.\n"
        f"player_to_fitness: {player_to_fitness}\n"
        f"selection_intensity: {selection_intensity}\n"
        f"numerator: {numerator}, denominator: {denominator}\n"
        f"source: {source}, target: {target}"
    )
    return 1/len(player_to_fitness.keys()) * numerator/denominator

@ludics.changes_one_individual
def fermi_transition_probability(source, target, choice_intensity, fitness_function=subgroup_pgg_fitness_function, **kwargs):
    """
    Returns the probability of transitioning between two states by Fermi
    imitation dynamics in a subgame pgg where only players who play will switch
    action.
    
    Parameters
    ----------
    source: numpy.array, the state being transitioned away from
    
    target: numpy.array, the state being transitioned to
    
    choice_intensity: float, the choice intensity of the dynamic

    fitness_function: func, the fitness function
    
    return
    ------
    float, the probability of transitioning between two states"""

    different_indices = np.where(source!=target)[0]
    if len(different_indices) > 1:
        return 0
    elif len(different_indices) == 0:
        return None

    player_to_fitness = fitness_function(state=source, **kwargs)
    index_of_difference = different_indices[0]
    if index_of_difference not in player_to_fitness:
        return 0

    changes = [
        ludics.fermi_imitation_function(
            delta=player_to_fitness[index_of_difference] - j,
            choice_intensity=choice_intensity,
            **kwargs,
        )
        for i,j in player_to_fitness.items() if source[i] == target[index_of_difference]
    ]

    scalar = 1 / (len(player_to_fitness.keys()) * (len(player_to_fitness.keys()) - 1))
    return (scalar * np.array(changes)).sum()

def wright_fisher_transition_probability(source, target, selection_intensity, mu, fitness_function=subgroup_pgg_fitness_function, **kwargs):
    """
    Returns the probability of transitioning between two states by a
    Wright-Fisher process in a subgame pgg where only players who play will
    switch action.
    
    Parameters
    ----------
    source: numpy.array, the state being transitioned away from
    
    target: numpy.array, the state being transitioned to
    
    selection_intensity: float, the selection intensity of the dynamic

    mu: float, the mutation probability

    fitness_function: func, the fitness function
    
    return
    ------
    float, the probability of transitioning between two states
    """
    N = len(source)
    different_indices = ludics.get_different_indices(source=source, target=target)
    if len(different_indices) == 0:
        return None

    player_to_fitness = fitness_function(state=source, **kwargs)
    denominator = sum(1 - selection_intensity + selection_intensity * j for j in player_to_fitness.values())
    if denominator == 0 or not np.isfinite(denominator):
        raise ValueError(
        "Invalid value in transition probability calculation.\n"
        f"player_to_fitness: {player_to_fitness}\n"
        f"selection_intensity: {selection_intensity}\n"
        f"source: {source}, target: {target}"
    )
    transition_dict = {
        0:(sum(1 - selection_intensity + selection_intensity * j for i,j in player_to_fitness.items() if source[i]==0)/denominator)*(1 - 2*mu) + mu,
        1:(sum(1 - selection_intensity + selection_intensity * j for i,j in player_to_fitness.items() if source[i]==1)/denominator)*(1 - 2*mu) + mu
        }
    transition_prob = 1
    for player_index in range(N):
        if player_index not in player_to_fitness and source[player_index] != target[player_index]:
            return 0
        elif player_index in player_to_fitness: 
            new_action = target[player_index]
            if new_action not in source and mu == 0:
                transition_prob = 0 
            transition_prob = transition_prob * transition_dict[new_action]
    return transition_prob

@ludics.changes_one_individual
def introspection_transition_probability(source, target, choice_intensity, d, r, contribution_vector, fitness_function=subgroup_pgg_fitness_function, **kwargs):
    """
    Returns the probability of transitioning between two states by introspection
    dynamics in a subgame pgg where only players who play will switch action.
    
    Parameters
    ----------
    source: numpy.array, the state being transitioned away from
    
    target: numpy.array, the state being transitioned to
    
    choice_intensity: float, the choice intensity of the dynamic

    d: int, the group size

    r: float, the return on investment

    contribution_vector: numpy.array, the contributions of each player
    
    return
    ------
    float, the probability of transitioning between two states"""

    different_indices = np.where(source!=target)[0]
    if len(different_indices) > 1:
        return 0
    elif len(different_indices) == 0:
        return None

    index_of_difference = different_indices[0]
    player_to_fitness = fitness_function(state=source, d=d, r=r, contribution_vector=contribution_vector, **kwargs)
    if index_of_difference not in player_to_fitness:
        return 0
    transition_difference = contribution_vector[index_of_difference] * (1 - r/d)
    if source[index_of_difference] == 1:
        transition_difference = -1 * transition_difference

    return 1/d * ludics.fermi_imitation_function(delta=transition_difference, choice_intensity=choice_intensity)

def aspiration_transition_probability(source, target, choice_intensity, aspiration,fitness_function=subgroup_pgg_fitness_function, **kwargs):
    """
    Returns the probability of transitioning between two states by aspiration
    dynamics in a subgame pgg where only players who play will switch action.
    
    Parameters
    ----------
    source: numpy.array, the state being transitioned away from
    
    target: numpy.array, the state being transitioned to
    
    choice_intensity: float, the choice intensity of the dynamic

    aspiration: float, the aspiration level
        
    fitness_function: func, the fitness function

    return
    ------
    float, the probability of transitioning between two states"""

    different_indices = np.where(source!=target)[0]
    if len(different_indices) > 1:
        return 0
    elif len(different_indices) == 0:
        return None

    index_of_difference = different_indices[0]
    player_to_fitness = fitness_function(state=source, **kwargs)
    if index_of_difference not in player_to_fitness:
        return 0

    return 1/len(player_to_fitness.keys()) * ludics.fermi_imitation_function(delta=(player_to_fitness[index_of_difference] - aspiration), choice_intensity=choice_intensity)


def markov_chain(
    initial_state,
    number_of_strategies,
    fitness_function,
    compute_transition_probability,
    seed,
    individual_to_action_mutation_probability=None,
    warmup=0,
    iterations=10000,
    **kwargs,
):
    r"""
    Given an initial state, simulates a markov chain under a fitness function
    and a population dynamic. Moves between neighbouring states and returns the
    sets in the order they were visited in, and the number of times each state
    was visited.

    Parameters
    -----------
    initial_state: numpy.array - the state that our markov chain is in at $t=0$

    number_of_strategies: int - the number of actions available to each player

    fitness_function: func - takes a state and returns the fitness of each
    individual

    compute_transition_probability: func - takes two states and returns the
    probability of transitioning from one state to another.

    seed: int - the seed for the random process.

    individual_to_action_mutation_probability: numpy.array - an N x (number of
    strategies) array where $\mu_{ik}$ gives the probability of player $i$
    mutating to type $k$. By default, set to None, which gives an array of all
    zeros.

    warmup: int - the number of iterations before we begin tracking the
    distribution of steps

    iterations: int - the number of iterations in the simulation. By default,
    this is set to 10000

    returns
    --------
    tuple - (the states in the order visited, the count of how often each state
    was visited)"""

    np.random.seed(seed)

    neighbourhood_only = getattr(
        compute_transition_probability, "changes_one_individual", False
    )

    if individual_to_action_mutation_probability is None:
        individual_to_action_mutation_probability = np.zeros(
            shape=(len(initial_state), number_of_strategies)
        )

    states_over_time = []
    if warmup == 0:
        states_over_time.append(tuple(initial_state))

    current_state = initial_state

    state_to_neighourhood_and_transition_probabilities = {}

    for time_step in range(iterations - 1):
        current_state_key = tuple(current_state.tolist())
        try:
            neighbourhood, transition_probabilities = (
                state_to_neighourhood_and_transition_probabilities[current_state_key]
            )

        except KeyError:
            neighbourhood = list(
                ludics.get_neighbourhood_states(
                    state=current_state, number_of_strategies=number_of_strategies, neighbourhood_only=neighbourhood_only
                )
            )

            kwargs_with_strategies_and_seed = {
                **kwargs,
                "number_of_strategies": number_of_strategies,
                "seed": seed,
            }
            try:
                probs = []
                for next_state in neighbourhood:
                    probs.append(ludics.apply_mutation_probability(
                                                source=current_state,
                                                target=next_state,
                                                transition_probability=compute_transition_probability(
                                                source=current_state,
                                                target=next_state,
                                                fitness_function=fitness_function,
                                                generator=generator_for(seed=time_step),
                                                **kwargs_with_strategies_and_seed,
                                                ),
                                                individual_to_action_mutation_probability=individual_to_action_mutation_probability,
                                            ))
                transition_probabilities = np.array(probs, dtype=float)
            except TypeError:
                raise TypeError(
                    "Error in calculating transition probability. Check that your fitness function accepts **kwargs"
                )

            neighbourhood.append(current_state)
            transition_probabilities = np.append(
                transition_probabilities, 1 - transition_probabilities.sum()
            )

            state_to_neighourhood_and_transition_probabilities[current_state_key] = (
                neighbourhood,
                transition_probabilities,
            )

        next_state_index = np.random.choice(
            len(neighbourhood), p=transition_probabilities
        )

        current_state = neighbourhood[next_state_index]

        if time_step >= warmup - 1:
            states_over_time.append(tuple(current_state.tolist()))

    state_distribution = collections.Counter(states_over_time)

    return (states_over_time, state_distribution)