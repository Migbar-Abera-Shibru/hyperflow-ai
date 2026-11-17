"""
Deficit-Oriented Expansion (DOE) for HyperFlow AI.

This is the core algorithm from the HyperAgent paper:
"During execution, HyperAgent dynamically realizes each subtask by 
constructing a state-conditioned tool support graph through deficit-
oriented expansion."

Key concepts:
1. Deficit Set - Unresolved input requirements
2. Deficit-Oriented Expansion - Beam search to resolve deficits
3. Tool-Schema Support - Measuring support strength between tools and inputs
4. State-Conditioned Expansion - Adapting to current agent state

The algorithm:
1. Start with terminal tool and its deficits
2. For each expansion step, find producers that resolve deficits
3. Score producers by overlap with deficit set
4. Beam search to find complete support graphs
5. Select best complete support graph

Production considerations:
- Efficient sparse matrix operations for support lookup
- Configurable beam width and depth
- Early termination when complete graph found
- Parallel expansion for performance
- Memory-efficient candidate management
"""

from dataclasses import dataclass
import logging
from typing import Optional
from uuid import UUID

import numpy as np

from src.hyperflow.core.models import HyperEdge, NodeType, ToolSchemaHypergraph
from src.hyperflow.core.support import AgentState, SupportGraph, SupportGraphCandidate


logger = logging.getLogger(__name__)

@dataclass
class DOEConfig:
    # config for deficit oriented expansion

    # beam search parameters
    beam_width: int = 5
    max_depth: int = 10

    # scoring thresholds
    min_support_weight: float = 0.3
    deficit_completion_threshold: float = 0.9

    # expansion limits
    max_producers_per_deficit: int = 3
    max_candidates_total: int = 100

    # performance
    use_sparse_matrix: bool = True
    parallel_expansion: bool = False

class DeficitOrientedExpansion:
    """
    Deficit-Oriented Expansion algorithm.
    
    Implements the beam search over hypergraph to find
    complete tool support graphs for subtasks.
    
    The algorithm is state-conditioned: it considers what
    inputs are already available in the agent state.
    
    Process:
    1. Initialize with terminal tool
    2. Compute initial deficit set
    3. Expand candidates by adding producer tools
    4. Score candidates by remaining deficits
    5. Prune to beam width
    6. Repeat until complete or max depth
    7. Return best complete support graph
    """
    def __init__(self, hypergraph: ToolSchemaHypergraph, config: Optional[DOEConfig] = None):
        """
        Initialize DOE.
        
        Args:
            hypergraph: The Tool-Schema Hypergraph
            config: Configuration options
        """
        self.hypergraph = hypergraph
        self.config = config or DOEConfig()

        # precompute support matrix for efficient lookup
        self._build_support_index()

    def _build_support_index(self) -> None:
        """
        Build efficient indexes for support lookup.
        
        Creates:
        1. support_matrix: (num_inputs, num_tools) sparse matrix
        2. input_index: input node ID -> matrix row
        3. tool_index: tool ID -> matrix column
        """
        # get all input nodes and tools
        self.input_nodes = [
            n for n in self.hypergraph.nodes.values()
            if n.node_type == NodeType.INPUT_SCHEMA
        ]
        self.tools = list(self.hypergraph.hyperedges.values())

        # build indexes
        self.input_index = {n.id: i for i, n in enumerate(self.input_nodes)}
        self.tool_index = {t.id: j for j , t in enumerate(self.tools)}

        # build support matrix
        self.support_matrix = np.zeros((len(self.input_nodes), len(self.tools)))

        for dep in self.hypergraph.dependencies.values():
            if dep.target_node not in self.input_index:
                continue

            row = self.input_index[dep.target_node]

            # find which tools produce the source
            for tool_id, tool in self.hypergraph.hyperedges.items():
                if dep.source_node in tool.output_nodes:
                    col = self.tool_index[tool_id]
                    if dep.weight > self.support_matrix[row, col]:
                        self.support_matrix[row, col] = dep.weight

        logger.info(f"Built support matrix: {self.support_matrix.shape}")

    def expand(self, terminal_tool_id: UUID, agent_state: AgentState) -> Optional[SupportGraph]:
        """
        Expand from a terminal tool to find a complete support graph.
        
        Args:
            terminal_tool_id: The terminal tool for the subtask
            agent_state: Current agent state (available bindings)
            
        Returns:
            Complete support graph, or None if not found
        """
        logger.debug(f"Expanding terminal tool: {terminal_tool_id}")

        # get the terminal tool
        terminal_tool = self.hypergraph.hyperedges.get(terminal_tool_id)
        if not terminal_tool:
            logger.error(f"Terminal tool {terminal_tool_id} not found")
            return None

        # initialize candidate
        initital_candidate = self._inititalize_candidate(
            terminal_tool, agent_state
        )

        # if already complete, return immediately
        if initital_candidate.is_complete():
            logger.info(f"Initial candidate already complete")
            return self._build_support_graph(initital_candidate)

        # beam serach
        candidates = [initital_candidate]

        for depth in range(self.config.max_depth):
            logger.debug(f"Expanision depth {depth + 1}: {len(candidates)} candidates")

            # expand all candidates
            new_candidates = []
            for candidate in candidates:
                expanded = self._expand_candidate(candidate, agent_state)
                new_candidates.expand(expanded)

            # remove duplicates
            new_candidates = self._deduplicate_candidates(new_candidates)

            #score and prune
            scored_candidates = self._score_candidates(new_candidates)
            candidates = self._prune_candodates(scored_candidates)

            # check if any candidate is complete
            complete_candidates = [c for c in candidates if c.is_complete()]
            if complete_candidates:
                # return the best complete candidate
                best = sorted(
                    complete_candidates,
                    key=lambda c:(c.deficits.get_deficit_score(), -c.score)
                )[0]
                logger.info(f"Found complete support graph at depth{depth + 1}")
                return self._build_support_graph(best)

            # check if we have exhausted the search space
            if not candidates:
                logger.warning("No candidates left, expansion failed")
                return None


        # max depth reached
        logger.warning(f"Max depth { self.config.max_depth} reached without completion")

        # return the best incomplete candidate(better than nothing)
        if candidates:
            best = sorted(candidates, key=lambda c:(c.deficits.get_deficit_score(), -c.score))[0]
            logger.warning(f"Returning incomplete graph with {best.deficits.get_deficit_score()} deficits")
            return self._build_support_graph(best)

        return None

    def _initialize_candidate(self, terminal_tool: HyperEdge, agent_state: AgentState) -> SupportGraphCandidate:
        """
        Initialize a candidate with the terminal tool.
        
        Computes initial deficit set based on available state.
        """



