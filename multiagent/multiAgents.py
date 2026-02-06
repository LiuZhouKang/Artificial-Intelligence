# multiAgents.py
# --------------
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
import math

from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.

        在此设计更优的评估函数。

        该评估函数接收当前状态与建议的后续状态（pacman.py），返回数值，数值越高表示效果越佳。

        下面的代码从状态中提取了有用的信息，例如
        剩余食物（newFood）和移动后的吃豆人位置（newPos）。
        newScaredTimes 保存了每个幽灵因吃豆人吃下能量豆而
        保持恐惧状态的步数。

        打印这些变量以查看获取的结果，然后将它们组合起来
        创建一个精妙的评估函数。
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        "*** YOUR CODE HERE ***"

        # 计算到最近食物的距离的倒数
        foodList = newFood.asList()
        if foodList:
            minFoodDist = min([manhattanDistance(newPos, food) for food in foodList])
            foodScore = 1.0 / minFoodDist
        else:
            foodScore = 0  # 没有食物了

        # 求出最近的鬼怪距离吃豆人的距离，计算危险值
        min_index = -1
        min_nearestGhost = math.inf

        for ghostState in newGhostStates:
            dist = manhattanDistance(newPos, ghostState.configuration.pos)
            if min_nearestGhost > dist:
                min_nearestGhost = dist
                min_index += 1

        # 此时对于newScaredTimes信息我们也尽量要加以利用上
        # 如果此时幽灵害怕，即吃豆人可以吃掉它，那么此时二者的距离越近越好
        if newScaredTimes[min_index] > 0:
            # 恐惧状态下，距离越近越好，但也要避免太近而浪费恐惧时间
            if min_nearestGhost <= 1:  # 非常近，可以吃掉
                dangerScore = 100  # 很大的正数奖励
            else:
                dangerScore = 1.0 / min_nearestGhost
        else:
            # 正常状态下，距离越远越好
            if min_nearestGhost <= 1:    # 太近了，危险
                dangerScore = -1000  # 给一个很大的负数惩罚
            elif min_nearestGhost <= 2:  # 有点近，轻度惩罚
                dangerScore = -10
            else:
                # 距离较远，给予轻微奖励，但奖励随着距离增加而减少
                dangerScore = 1.0 / min_nearestGhost

        # print("Action:",action,"Score:",successorGameState.getScore(),"Danger:",dangerScore,"Food:",foodScore,"Total:",successorGameState.getScore()+foodScore+dangerScore)
        return successorGameState.getScore() + foodScore + dangerScore

def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state

        返回当前游戏状态下基于 self.depth 和 self.evaluationFunction 的最小最大策略动作。

        以下方法调用在实现最小最大策略时可能有所帮助：

        gameState.getLegalActions(agentIndex):
        返回某个智能体的合法行动列表
        agentIndex=0 表示吃豆人，幽灵为 >= 1

        gameState.generateSuccessor(agentIndex, action):
        返回智能体采取行动后的后续游戏状态

        gameState.getNumAgents():
        返回游戏中代理总数

        gameState.isWin():
        判断当前游戏状态是否为获胜状态

        gameState.isLose():
        判断当前游戏状态是否为失败状态
        """
        "*** YOUR CODE HERE ***"

        # 这里首先实现极大极小辅助函数
        def minimax(state, depth, agentIndex):
            # 递归出口：到达最大深度或游戏结束
            if depth == self.depth or state.isWin() or state.isLose():
                return self.evaluationFunction(state), None

            # 获取当前代理的合法动作
            legalActions = state.getLegalActions(agentIndex)

            # 如果没有合法动作，则返回当前状态的评估值
            if not legalActions:
                return self.evaluationFunction(state), None

            # 如果是Pacman的回合-极大
            if agentIndex == 0:
                maxValue = float("-inf")
                bestAction = None

                for action in legalActions:
                    # 生成后继状态
                    successor = state.generateSuccessor(agentIndex, action)

                    # 递归调用，下一个回合是幽灵
                    value, _ = minimax(successor, depth, agentIndex + 1)

                    # 更新最大值和最佳动作
                    if value > maxValue:
                        maxValue = value
                        bestAction = action

                return maxValue, bestAction

            # 如果是幽灵的回合-极小
            else:
                minValue = float("inf")

                for action in legalActions:
                    # 生成后继状态
                    successor = state.generateSuccessor(agentIndex, action)

                    # 检查是否是最后一个幽灵
                    if agentIndex == state.getNumAgents() - 1:
                        # 如果是最后一个幽灵，增加深度，下一个是Pacman
                        value, _ = minimax(successor, depth + 1, 0)
                    else:
                        # 否则，继续下一个幽灵
                        value, _ = minimax(successor, depth, agentIndex + 1)

                    # 更新最小值
                    if value < minValue:
                        minValue = value

                return minValue, None

        # 从根节点开始调用极小极大算法
        _, bestAction = minimax(gameState, 0, 0)
        return bestAction
        util.raiseNotDefined()


class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)

    采用α-β剪枝的最小最大策略代理（问题3）
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        "*** YOUR CODE HERE ***"
        # 同样的，这里先实现辅助函数
        def alphaBeta(state, depth, agentIndex, alpha, beta):
            # 递归出口：到达最大深度或游戏结束
            if depth == self.depth or state.isWin() or state.isLose():
                return self.evaluationFunction(state), None

            # 获取当前代理的合法动作
            legalActions = state.getLegalActions(agentIndex)

            # 如果没有合法动作，则返回当前状态的评估值
            if not legalActions:
                return self.evaluationFunction(state), None

            # 如果是Pacman的回合-极大
            if agentIndex == 0:
                maxValue = float("-inf")
                bestAction = None

                for action in legalActions:
                    # 生成后继状态
                    successor = state.generateSuccessor(agentIndex, action)

                    # 递归调用，下一个回合是幽灵
                    value, _ = alphaBeta(successor, depth, agentIndex + 1, alpha, beta)

                    # 更新最大值和最佳动作
                    if value > maxValue:
                        maxValue = value
                        bestAction = action

                    # 更新alpha值
                    alpha = max(alpha, maxValue)

                    # 剪枝：如果当前值已经大于beta，则不需要继续搜索
                    if maxValue > beta:
                        return maxValue, bestAction

                return maxValue, bestAction

            # 如果是幽灵的回合-极小
            else:
                minValue = float("inf")

                for action in legalActions:
                    # 生成后继状态
                    successor = state.generateSuccessor(agentIndex, action)

                    # 检查是否是最后一个幽灵
                    if agentIndex == state.getNumAgents() - 1:
                        # 如果是最后一个幽灵，增加深度，下一个是Pacman
                        value, _ = alphaBeta(successor, depth + 1, 0, alpha, beta)
                    else:
                        # 否则，继续下一个幽灵
                        value, _ = alphaBeta(successor, depth, agentIndex + 1, alpha, beta)

                    # 更新最小值
                    if value < minValue:
                        minValue = value

                    # 更新beta值
                    beta = min(beta, minValue)

                    # 剪枝：如果当前值已经小于alpha，则不需要继续搜索
                    if minValue < alpha:
                        return minValue, None

                return minValue, None

        # 初始化alpha和beta
        alpha = float("-inf")
        beta = float("inf")

        # 从根节点开始调用alpha-beta算法
        _, bestAction = alphaBeta(gameState, 0, 0, alpha, beta)
        return bestAction
        util.raiseNotDefined()

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.

        使用 self.depth 和 self.evaluationFunction 返回期望最大值策略

        所有幽灵都应被建模为从其合法动作中均匀随机选择。
        """
        "*** YOUR CODE HERE ***"
        # 同上面的极大极小算法一样，这里先实现期望最大辅助函数
        def expectimax(state, depth, agentIndex):
            """
            期望最大算法

            参数:
            state: 当前游戏状态
            depth: 当前搜索深度
            agentIndex: 当前要移动的代理索引（0=Pacman，>=1=幽灵）

            返回:
            对于最大化层(Pacman): 返回（最大评估值，最佳动作）
            对于期望层(幽灵): 返回期望评估值
            """
            # 递归出口：到达最大深度或游戏结束
            if depth == self.depth or state.isWin() or state.isLose():
                return self.evaluationFunction(state), None

            # 获取当前代理的合法动作
            legalActions = state.getLegalActions(agentIndex)

            # 如果没有合法动作，则返回当前状态的评估值
            if not legalActions:
                return self.evaluationFunction(state), None

            # 如果是Pacman的回合-极大
            if agentIndex == 0:
                maxValue = float("-inf")
                bestAction = None

                for action in legalActions:
                    # 生成后继状态
                    successor = state.generateSuccessor(agentIndex, action)

                    # 递归调用，下一个回合是幽灵
                    value, _ = expectimax(successor, depth, agentIndex + 1)

                    # 更新最大值和最佳动作
                    if value > maxValue:
                        maxValue = value
                        bestAction = action

                return maxValue, bestAction

            # 如果是幽灵的回合-期望
            else:
                totalValue = 0
                numActions = len(legalActions)

                for action in legalActions:
                    # 生成后继状态
                    successor = state.generateSuccessor(agentIndex, action)

                    # 检查是否是最后一个幽灵
                    if agentIndex == state.getNumAgents() - 1:
                        # 如果是最后一个幽灵，增加深度，下一个是Pacman
                        value, _ = expectimax(successor, depth + 1, 0)
                    else:
                        # 否则，继续下一个幽灵
                        value, _ = expectimax(successor, depth, agentIndex + 1)

                    # 累加所有动作的值
                    totalValue += value

                # 计算期望值：所有动作值的平均值，这里就是期望最大算法与极大极小算法的区别，ghost_level的效果不再是取最小，而是取平均
                expectedValue = totalValue / numActions
                return expectedValue, None

        # 从根节点开始调用期望最大算法
        _, bestAction = expectimax(gameState, 0, 0)
        return bestAction

        util.raiseNotDefined()

def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: <write something here so we know what you did>

    你那极致的捉鬼、抓弹珠、大吃特吃、势不可挡的
    评估功能（问题5）。

    描述：<在此处填写内容以便我们了解你的操作>
    """
    "*** YOUR CODE HERE ***"
    # Q5其实和Q1差不多，我觉得我们Q1的实现就挺不错了，那么Q5就在Q1的基础上再新增一个剩余能量豆的状态就够了

    # 首先获取基础数据
    newPos = currentGameState.getPacmanPosition()
    newFood = currentGameState.getFood()
    newGhostStates = currentGameState.getGhostStates()
    newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]
    capsules = currentGameState.getCapsules()

    foodList = newFood.asList()

    # 计算到最近食物的距离的倒数
    if foodList:
        minFoodDist = min([manhattanDistance(newPos, food) for food in foodList])
        foodScore = 1.0 / minFoodDist
    else:
        foodScore = 0  # 没有食物了

    # 求出最近的鬼怪距离吃豆人的距离，计算危险值
    min_index = -1
    min_nearestGhost = math.inf

    for ghostState in newGhostStates:
        dist = manhattanDistance(newPos, ghostState.configuration.pos)
        if min_nearestGhost > dist:
            min_nearestGhost = dist
            min_index += 1

    # 此时对于newScaredTimes信息我们也尽量要加以利用上
    # 如果此时幽灵害怕，即吃豆人可以吃掉它，那么此时二者的距离越近越好
    if newScaredTimes[min_index] > 0:
        # 恐惧状态下，距离越近越好，但也要避免太近而浪费恐惧时间
        if min_nearestGhost <= 1:  # 非常近，可以吃掉
            dangerScore = 100  # 很大的正数奖励
        else:
            dangerScore = 1.0 / min_nearestGhost
    else:
        # 正常状态下，距离越远越好
        if min_nearestGhost <= 1:  # 太近了，危险
            dangerScore = -1000  # 给一个很大的负数惩罚
        elif min_nearestGhost <= 2:  # 有点近，轻度惩罚
            dangerScore = -10
        else:
            # 距离较远，给予轻微奖励，但奖励随着距离增加而减少
            dangerScore = 1.0 / min_nearestGhost

    # 剩余能量豆的状态
    capsuleCount = len(capsules)
    capsuleScore = -capsuleCount * 20

    #print("Score:",currentGameState.getScore(),"Danger:",dangerScore,"Food:",foodScore,"Capsule:",capsuleScore,"Total:",currentGameState.getScore()+foodScore+dangerScore+capsuleScore)
    return currentGameState.getScore() + foodScore + dangerScore + capsuleScore

    util.raiseNotDefined()

# Abbreviation
better = betterEvaluationFunction
