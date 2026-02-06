# search.py
# ---------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


"""
In search.py, you will implement generic search algorithms which are called by
Pacman agents (in searchAgents.py).
"""

import util

class SearchProblem:
    """
    This class outlines the structure of a search problem, but doesn't implement
    any of the methods (in object-oriented terminology: an abstract class).

    You do not need to change anything in this class, ever.
    """

    def getStartState(self):
        """
        Returns the start state for the search problem.
        """
        util.raiseNotDefined()

    def isGoalState(self, state):
        """
          state: Search state

        Returns True if and only if the state is a valid goal state.
        """
        util.raiseNotDefined()

    def getSuccessors(self, state):
        """
          state: Search state

        For a given state, this should return a list of triples, (successor,
        action, stepCost), where 'successor' is a successor to the current
        state, 'action' is the action required to get there, and 'stepCost' is
        the incremental cost of expanding to that successor.
        """
        util.raiseNotDefined()

    def getCostOfActions(self, actions):
        """
         actions: A list of actions to take

        This method returns the total cost of a particular sequence of actions.
        The sequence must be composed of legal moves.
        """
        util.raiseNotDefined()


def tinyMazeSearch(problem):
    """
    Returns a sequence of moves that solves tinyMaze.  For any other maze, the
    sequence of moves will be incorrect, so only use this for tinyMaze.
    """
    from game import Directions
    s = Directions.SOUTH
    w = Directions.WEST
    return  [s, s, w, s, w, w, s, w]

def depthFirstSearch(problem: SearchProblem):
    """
    Search the deepest nodes in the search tree first.

    Your search algorithm needs to return a list of actions that reaches the
    goal. Make sure to implement a graph search algorithm.

    To get started, you might want to try some of these simple commands to
    understand the search problem that is being passed in:

    print("Start:", problem.getStartState())
    print("Is the start a goal?", problem.isGoalState(problem.getStartState()))
    print("Start's successors:", problem.getSuccessors(problem.getStartState()))

    首先搜索搜索树中最深的节点。

    您的搜索算法需要返回一条能到达目标的操作序列。
    请确保实现图搜索算法。

    开始时，您可尝试以下简单命令来理解传入的搜索问题：

    print(“起始状态：”, problem.getStartState())
    print(“起始状态是否为目标？”, problem.isGoalState(problem.getStartState()))
    print(“起始状态的后继状态：”, problem.getSuccessors(problem.getStartState()))
    """
    "*** YOUR CODE HERE ***"
    # print("Start:", problem.getStartState())
    # print("Is the start a goal?", problem.isGoalState(problem.getStartState()))
    # print("Start's successors:", problem.getSuccessors(problem.getStartState()))

    # 获取当前节点的状态
    curnode = problem.getStartState()

    # 看看是否可以提前结束
    if problem.isGoalState(curnode):
        return []

    # 开始深度优先搜索--使用栈
    stack = util.Stack()
    visits = []

    # 栈中存放((node, [path_to_state]))
    stack.push((curnode, []))

    # 开始遍历
    while not stack.isEmpty():
        node, path = stack.pop()
        if node not in visits:
            visits.append(node)
            if problem.isGoalState(node):
                return path

            # 获取所有后继状态
            for successor in problem.getSuccessors(node):
                if successor[0] not in visits:
                    # 将新状态和到达该状态的路径压入栈
                    new_path = path + [successor[1]]
                    stack.push((successor[0], new_path))

    util.raiseNotDefined()



def breadthFirstSearch(problem: SearchProblem):
    """Search the shallowest nodes in the search tree first."""
    "*** YOUR CODE HERE ***"

    # 获取当前节点的状态
    curnode = problem.getStartState()

    # 看看是否可以提前结束
    if problem.isGoalState(curnode):
        return []

    # 开始宽度优先搜索--使用队列
    queue = util.Queue()
    visits = []

    # 队列中存放((node, [path_to_state]))
    queue.push((curnode, []))

    # 开始遍历
    while not queue.isEmpty():
        node, path = queue.pop()
        if node not in visits:
            visits.append(node)
            # 检查是不是目标状态，是的话，直接返回路径
            if problem.isGoalState(node):
                return path

            # 获取所有后继状态
            for successor in problem.getSuccessors(node):
                if successor[0] not in visits:
                    # 将新状态和到达该状态的路径压入栈
                    new_path = path + [successor[1]]
                    queue.push((successor[0], new_path))
    util.raiseNotDefined()

def uniformCostSearch(problem: SearchProblem):
    """Search the node of least total cost first."""
    "*** YOUR CODE HERE ***"

    # 获取当前节点的状态
    curnode = problem.getStartState()

    # 开始有信息代价搜索--使用优先队列
    # 其中优先队列中的元素按照累积代价升序排序
    pq = util.PriorityQueue()

    # 记录每个状态所对应的最小累积代价
    visits = {}

    # 优先队列中存放((node, [path_to_state], cost),优先级为累积代价
    pq.push((curnode, [], 0), 0)
    visits[curnode] = 0

    while not pq.isEmpty():
        node, path, cur_cost = pq.pop()
        # 看看当前状态是否是新状态或者当前状态虽然是已被访问过的状态，但是现在找到了一个不会比之前大的路径代码，这样子可以减小搜索树的分支
        if (node not in visits) or (cur_cost <= visits[node]):
            # 检查是不是目标状态，是的话，直接返回路径
            if problem.isGoalState(node):
                return path

        # 获取所有后继状态
        for successor in problem.getSuccessors(node):
            new_cost = cur_cost + successor[2]
            new_path = path + [successor[1]]

            #  看看这是否是一个新的状态，或者找到了更低的代价到达该状态
            if (successor[0] not in visits) or (new_cost < visits[successor[0]]):
                visits[successor[0]] = new_cost
                pq.push((successor[0], new_path, new_cost), new_cost)

    util.raiseNotDefined()

def nullHeuristic(state, problem=None):
    """
    A heuristic function estimates the cost from the current state to the nearest
    goal in the provided SearchProblem.  This heuristic is trivial.
    """
    return 0

def aStarSearch(problem: SearchProblem, heuristic=nullHeuristic):
    """Search the node that has the lowest combined cost and heuristic first."""
    "*** YOUR CODE HERE ***"

    # 获取当前节点的状态
    curnode = problem.getStartState()

    # 开始A*搜索--使用优先队列
    # 其中优先队列中的元素按照 f(n) = g(n) + h(n) 排序
    pq = util.PriorityQueue()

    # 记录每个状态所对应的最小累积代价 g(n)
    visits = {}

    # 计算起始节点的启发式值 h(n)
    h_start = heuristic(curnode, problem)

    # 优先队列中存放((node, [path_to_state], g_cost), 优先级为 f_cost = g_cost + h_cost
    pq.push((curnode, [], 0), 0 + h_start)
    visits[curnode] = 0

    while not pq.isEmpty():
        node, path, cur_g = pq.pop()

        # 看看当前状态是否是新状态或者当前状态虽然是已被访问过的状态，
        # 但是现在找到了一个不会比之前大的路径代价，这样子可以减小搜索树的分支
        if (node not in visits) or (cur_g <= visits[node]):
            # 检查是不是目标状态，是的话，直接返回路径
            if problem.isGoalState(node):
                return path

        # 获取所有后继状态
        for successor in problem.getSuccessors(node):
            # successor[0] 是下一个状态，successor[1] 是动作，successor[2] 是步骤代价
            new_g = cur_g + successor[2]
            new_path = path + [successor[1]]

            # 计算新状态的启发式值 h(n)
            h_value = heuristic(successor[0], problem)

            # 计算 f(n) = g(n) + h(n)
            f_value = new_g + h_value

            # 看看这是否是一个新的状态，或者找到了更低的g代价到达该状态
            if (successor[0] not in visits) or (new_g < visits[successor[0]]):
                visits[successor[0]] = new_g
                pq.push((successor[0], new_path, new_g), f_value)
    util.raiseNotDefined()


# Abbreviations
bfs = breadthFirstSearch
dfs = depthFirstSearch
astar = aStarSearch
ucs = uniformCostSearch
