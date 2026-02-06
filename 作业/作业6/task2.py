import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import time
from abc import ABC, abstractmethod
from pathlib import Path


# 设置中文字体
def set_chinese_font():
    """设置中文字体以正确显示中文"""
    font_name = ['Microsoft YaHei', 'SimHei', 'SimSun']
    # 尝试使用可用的字体
    available_fonts = matplotlib.font_manager.get_font_names()
    for font in font_name:
        if font in available_fonts:
            matplotlib.rcParams['font.sans-serif'] = [font]
            matplotlib.rcParams['axes.unicode_minus'] = False  # 正常显示负号
            return True
    return False


# 设置可视化样式
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
COLORS = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E']

# 设置中文字体
set_chinese_font()


class BayesianNetworkConfig:
    """贝叶斯网络配置类"""

    def __init__(self, variables, parents, cpts, variable_descriptions):
        self.variables = variables
        self.parents = parents
        self.cpts = cpts
        self.variable_descriptions = variable_descriptions

    @classmethod
    def create_rain_network(cls):
        """创建雨天草坪网络的配置"""
        return cls(
            variables=['Cloudy', 'Sprinkler', 'Rain', 'WetGrass'],
            parents={
                'Cloudy': [],
                'Sprinkler': ['Cloudy'],
                'Rain': ['Cloudy'],
                'WetGrass': ['Sprinkler', 'Rain']
            },
            cpts={
                'Cloudy': {True: 0.5, False: 0.5},
                'Sprinkler': {
                    (True,): 0.10,  # P(S=T|C=T)
                    (False,): 0.50  # P(S=T|C=F)
                },
                'Rain': {
                    (True,): 0.80,  # P(R=T|C=T)
                    (False,): 0.20  # P(R=T|C=F)
                },
                'WetGrass': {
                    (True, True): 0.99,  # P(W=T|S=T,R=T)
                    (True, False): 0.90,  # P(W=T|S=T,R=F)
                    (False, True): 0.90,  # P(W=T|S=F,R=T)
                    (False, False): 0.00  # P(W=T|S=F,R=F)
                }
            },
            variable_descriptions={
                'Cloudy': '是否多云',
                'Sprinkler': '洒水器是否开启',
                'Rain': '是否下雨',
                'WetGrass': '草坪是否湿润'
            }
        )


class BayesianNetwork:
    """贝叶斯网络类"""

    def __init__(self, config):
        self.config = config
        self.variables = config.variables
        self.parents = config.parents
        self.cpts = config.cpts

    def get_topological_order(self):
        """获取变量的拓扑排序"""
        return self.variables

    def sample_variable(self, variable, evidence):
        """
        根据给定证据采样一个变量
        """
        if variable == 'Cloudy':
            p_true = self.cpts['Cloudy'][True]
            return np.random.random() < p_true

        elif variable == 'Sprinkler':
            cloudy = evidence['Cloudy']
            p_true = self.cpts['Sprinkler'][(cloudy,)]
            return np.random.random() < p_true

        elif variable == 'Rain':
            cloudy = evidence['Cloudy']
            p_true = self.cpts['Rain'][(cloudy,)]
            return np.random.random() < p_true

        elif variable == 'WetGrass':
            sprinkler = evidence['Sprinkler']
            rain = evidence['Rain']
            p_true = self.cpts['WetGrass'][(sprinkler, rain)]
            return np.random.random() < p_true

        else:
            raise ValueError(f"未知变量: {variable}")

    def compute_probability(self, variable, value, evidence):
        """计算给定证据下变量的条件概率"""
        if variable == 'Cloudy':
            return self.cpts['Cloudy'][value]

        elif variable == 'Sprinkler':
            cloudy = evidence['Cloudy']
            p_true = self.cpts['Sprinkler'][(cloudy,)]
            return p_true if value else 1 - p_true

        elif variable == 'Rain':
            cloudy = evidence['Cloudy']
            p_true = self.cpts['Rain'][(cloudy,)]
            return p_true if value else 1 - p_true

        elif variable == 'WetGrass':
            sprinkler = evidence['Sprinkler']
            rain = evidence['Rain']
            p_true = self.cpts['WetGrass'][(sprinkler, rain)]
            return p_true if value else 1 - p_true

        else:
            raise ValueError(f"未知变量: {variable}")

    def get_joint_probability(self, assignment):
        """计算联合概率"""
        prob = 1.0
        for var in self.get_topological_order():
            value = assignment[var]
            # 获取父节点的值
            parent_values = tuple(assignment[p] for p in self.parents[var])
            if var == 'Cloudy':
                prob *= self.cpts['Cloudy'][value]
            else:
                cpt_key = parent_values
                p_true = self.cpts[var][cpt_key]
                prob *= p_true if value else (1 - p_true)
        return prob


class InferenceAlgorithm(ABC):
    """推理算法基类"""

    def __init__(self, network):
        self.network = network
        self.stats = {'execution_time': 0, 'samples_used': 0, 'estimates_history': []}

    @abstractmethod
    def query(self, query_var, evidence, num_samples):
        """执行查询"""
        pass

    def reset_stats(self):
        """重置统计信息"""
        self.stats = {'execution_time': 0, 'samples_used': 0, 'estimates_history': []}


class RejectionSampling(InferenceAlgorithm):
    """拒绝采样算法"""

    def __init__(self, network):
        super().__init__(network)
        self.accepted_samples = 0
        self.rejected_samples = 0

    def generate_prior_sample(self):
        """生成先验样本"""
        sample = {}
        for var in self.network.get_topological_order():
            sample[var] = self.network.sample_variable(var, sample)
        return sample

    def query(self, query_var, evidence, num_samples):
        """
        使用拒绝采样进行查询
        """
        start_time = time.time()
        self.reset_stats()
        self.accepted_samples = 0
        self.rejected_samples = 0

        counts = {True: 0, False: 0}

        for i in range(num_samples):
            # 生成样本
            sample = self.generate_prior_sample()

            # 检查是否与证据一致
            consistent = all(sample[var] == value for var, value in evidence.items())

            if consistent:
                self.accepted_samples += 1
                counts[sample[query_var]] += 1

                # 记录估计历史
                if self.accepted_samples > 0:
                    current_estimate = counts[True] / self.accepted_samples
                    self.stats['estimates_history'].append({'samples': i + 1, 'accepted': self.accepted_samples, 'estimate': current_estimate})
            else:
                self.rejected_samples += 1

        # 计算最终估计
        if self.accepted_samples > 0:
            estimate = counts[True] / self.accepted_samples
        else:
            estimate = 0.0

        # 更新统计信息
        self.stats['execution_time'] = time.time() - start_time
        self.stats['samples_used'] = num_samples
        self.stats['acceptance_rate'] = self.accepted_samples / num_samples

        return estimate

    def get_detailed_stats(self):
        """获取详细统计信息"""
        stats = self.stats.copy()
        stats['accepted_samples'] = self.accepted_samples
        stats['rejected_samples'] = self.rejected_samples
        stats['total_samples'] = self.accepted_samples + self.rejected_samples
        return stats


class LikelihoodWeighting(InferenceAlgorithm):
    """似然加权算法"""

    def __init__(self, network):
        super().__init__(network)

    def generate_weighted_sample(self, evidence):
        """生成加权样本"""
        sample = {}
        weight = 1.0

        for var in self.network.get_topological_order():
            if var in evidence:
                # 固定证据变量
                sample[var] = evidence[var]
                # 计算权重贡献
                weight *= self.network.compute_probability(var, evidence[var], sample)
            else:
                # 采样非证据变量
                sample[var] = self.network.sample_variable(var, sample)

        return sample, weight

    def query(self, query_var, evidence, num_samples):
        """
        使用似然加权进行查询
        """
        start_time = time.time()
        self.reset_stats()

        total_weight = 0.0
        weighted_sum = 0.0

        for i in range(num_samples):
            sample, weight = self.generate_weighted_sample(evidence)

            total_weight += weight
            if sample[query_var]:
                weighted_sum += weight

            # 记录估计历史
            if total_weight > 0:
                current_estimate = weighted_sum / total_weight
                self.stats['estimates_history'].append({'samples': i + 1, 'estimate': current_estimate, 'weight': weight})

        # 计算最终估计
        if total_weight > 0:
            estimate = weighted_sum / total_weight
        else:
            estimate = 0.0

        # 更新统计信息
        self.stats['execution_time'] = time.time() - start_time
        self.stats['samples_used'] = num_samples
        self.stats['total_weight'] = total_weight
        self.stats['average_weight'] = total_weight / num_samples if num_samples > 0 else 0

        return estimate


class ExactInference:
    """精确推理"""

    @staticmethod
    def enumerate_all(network, query_var, evidence):
        """
        使用枚举法进行精确推理
        """
        variables = network.get_topological_order()
        hidden_vars = [v for v in variables if v not in evidence]

        total_prob = 0.0
        query_prob = 0.0

        # 遍历所有可能的隐藏变量赋值
        for i in range(2 ** len(hidden_vars)):
            assignment = evidence.copy()

            # 为隐藏变量赋值
            for j, var in enumerate(hidden_vars):
                assignment[var] = bool((i >> j) & 1)

            # 计算联合概率
            joint_prob = network.get_joint_probability(assignment)
            total_prob += joint_prob

            # 如果查询变量为True，累加概率
            if assignment[query_var]:
                query_prob += joint_prob

        # 计算条件概率
        if total_prob > 0:
            return query_prob / total_prob
        else:
            return 0.0


class ExperimentRunner:
    """实验运行器"""

    def __init__(self, network_config):
        self.network = BayesianNetwork(network_config)
        self.rejection_sampler = RejectionSampling(self.network)
        self.likelihood_weighting = LikelihoodWeighting(self.network)
        self.exact_inference = ExactInference()

    def run_single_experiment(self, query_var, evidence, num_samples):
        """
        运行单个实验
        """
        print(f"\n运行实验: P({query_var}=True | {evidence})")
        print(f"采样次数: {num_samples:,}")
        print("-" * 50)

        # 精确推理
        exact_prob = self.exact_inference.enumerate_all(self.network, query_var, evidence)
        print(f"精确解: {exact_prob:.6f}")

        # 拒绝采样
        rs_estimate = self.rejection_sampler.query(query_var, evidence, num_samples)
        rs_stats = self.rejection_sampler.get_detailed_stats()

        # 似然加权
        lw_estimate = self.likelihood_weighting.query(query_var, evidence, num_samples)
        lw_stats = self.likelihood_weighting.stats

        # 计算误差
        rs_error = abs(rs_estimate - exact_prob)
        lw_error = abs(lw_estimate - exact_prob)

        print(f"拒绝采样: {rs_estimate:.6f} (误差: {rs_error:.6f}, 接受率: {rs_stats['acceptance_rate']:.4f})")
        print(f"似然加权: {lw_estimate:.6f} (误差: {lw_error:.6f}, 平均权重: {lw_stats['average_weight']:.6f})")

        return {
            'exact_prob': exact_prob,
            'rejection_sampling': {
                'estimate': rs_estimate,
                'error': rs_error,
                'stats': rs_stats
            },
            'likelihood_weighting': {
                'estimate': lw_estimate,
                'error': lw_error,
                'stats': lw_stats
            },
            'num_samples': num_samples,
            'query': f"P({query_var}=True | {evidence})"
        }

    def run_convergence_experiment(self, query_var, evidence, max_samples, step=100):
        """
        运行收敛性实验
        """
        print(f"\n运行收敛性实验: P({query_var}=True | {evidence})")
        print(f"最大采样次数: {max_samples:,}, 步长: {step}")
        print("-" * 50)

        exact_prob = self.exact_inference.enumerate_all(self.network, query_var, evidence)

        convergence_data = {
            'sample_sizes': [],
            'rs_estimates': [],
            'lw_estimates': [],
            'rs_errors': [],
            'lw_errors': [],
            'rs_acceptance_rates': [],
            'lw_avg_weights': []}

        for n in range(step, max_samples + 1, step):
            # 拒绝采样
            rs_estimate = self.rejection_sampler.query(query_var, evidence, n)
            rs_stats = self.rejection_sampler.get_detailed_stats()

            # 似然加权
            lw_estimate = self.likelihood_weighting.query(query_var, evidence, n)
            lw_stats = self.likelihood_weighting.stats

            # 记录数据
            convergence_data['sample_sizes'].append(n)
            convergence_data['rs_estimates'].append(rs_estimate)
            convergence_data['lw_estimates'].append(lw_estimate)
            convergence_data['rs_errors'].append(abs(rs_estimate - exact_prob))
            convergence_data['lw_errors'].append(abs(lw_estimate - exact_prob))
            convergence_data['rs_acceptance_rates'].append(rs_stats['acceptance_rate'])
            convergence_data['lw_avg_weights'].append(lw_stats['average_weight'])

            if n % (max_samples // 10) == 0:
                print(f"采样数 {n:,}: RS误差={abs(rs_estimate - exact_prob):.6f}, "f"LW误差={abs(lw_estimate - exact_prob):.6f}")

        return {'exact_prob': exact_prob, 'convergence_data': convergence_data, 'query': f"P({query_var}=True | {evidence})"}


class Visualizer:
    """可视化类"""

    @staticmethod
    def plot_convergence(convergence_results, save_path=None):
        """
        绘制收敛性图
        """
        data = convergence_results['convergence_data']
        exact_prob = convergence_results['exact_prob']

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. 估计值收敛图
        ax = axes[0, 0]
        ax.plot(data['sample_sizes'], data['rs_estimates'],
                label='拒绝采样', linewidth=2, alpha=0.8, color=COLORS[0])
        ax.plot(data['sample_sizes'], data['lw_estimates'],
                label='似然加权', linewidth=2, alpha=0.8, color=COLORS[1])
        ax.axhline(y=exact_prob, color='red', linestyle='--',
                   label=f'精确值: {exact_prob:.4f}', alpha=0.7)
        ax.set_xlabel('采样次数', fontsize=12)
        ax.set_ylabel('概率估计', fontsize=12)
        ax.set_title('概率估计收敛过程', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 2. 误差收敛图
        ax = axes[0, 1]
        ax.plot(data['sample_sizes'], data['rs_errors'],
                label='拒绝采样', linewidth=2, alpha=0.8, color=COLORS[0])
        ax.plot(data['sample_sizes'], data['lw_errors'],
                label='似然加权', linewidth=2, alpha=0.8, color=COLORS[1])
        ax.set_xlabel('采样次数', fontsize=12)
        ax.set_ylabel('绝对误差', fontsize=12)
        ax.set_title('误差收敛过程', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')

        # 3. 算法特性图
        ax = axes[1, 0]
        ax.plot(data['sample_sizes'], data['rs_acceptance_rates'],
                label='拒绝采样接受率', linewidth=2, alpha=0.8, color=COLORS[0])
        ax.set_xlabel('采样次数', fontsize=12)
        ax.set_ylabel('接受率', fontsize=12, color=COLORS[0])
        ax.set_title('拒绝采样接受率', fontsize=14, fontweight='bold')
        ax.tick_params(axis='y', labelcolor=COLORS[0])
        ax.grid(True, alpha=0.3)

        ax2 = ax.twinx()
        ax2.plot(data['sample_sizes'], data['lw_avg_weights'],
                 label='似然加权平均权重', linewidth=2, alpha=0.8, color=COLORS[1])
        ax2.set_ylabel('平均权重', fontsize=12, color=COLORS[1])
        ax2.tick_params(axis='y', labelcolor=COLORS[1])

        # 4. 最终性能比较
        ax = axes[1, 1]
        algorithms = ['拒绝采样', '似然加权']
        final_errors = [data['rs_errors'][-1], data['lw_errors'][-1]]

        bars = ax.bar(algorithms, final_errors, color=[COLORS[0], COLORS[1]], alpha=0.8)
        ax.set_ylabel('最终绝对误差', fontsize=12)
        ax.set_title('最终性能比较', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

        # 在柱状图上添加数值标签
        for bar, error in zip(bars, final_errors):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 0.0001, f'{error:.6f}', ha='center', va='bottom', fontsize=10)

        plt.suptitle(f'贝叶斯网络近似推理算法比较\n{convergence_results["query"]}',
                     fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存至: {save_path}")

        plt.show()

    @staticmethod
    def plot_network_structure(config, save_path=None):
        """绘制网络结构图"""
        import networkx as nx

        G = nx.DiGraph()

        # 添加节点
        for var in config.variables:
            G.add_node(var, label=f"{var}\n({config.variable_descriptions.get(var, '')})")

        # 添加边
        for child, parents in config.parents.items():
            for parent in parents:
                G.add_edge(parent, child)

        # 绘制图形
        plt.figure(figsize=(10, 8))
        pos = nx.spring_layout(G, seed=42)

        # 绘制节点
        nx.draw_networkx_nodes(G, pos, node_size=3000,
                               node_color=COLORS[0], alpha=0.8)

        # 绘制边
        nx.draw_networkx_edges(G, pos, arrowstyle='->', arrowsize=20,
                               edge_color='gray', width=2)

        # 绘制标签 - 使用matplotlib默认字体（已设置中文）
        labels = nx.get_node_attributes(G, 'label')
        nx.draw_networkx_labels(G, pos, labels=labels, font_size=10,
                                font_weight='bold')

        plt.title("贝叶斯网络结构图", fontsize=16, fontweight='bold')
        plt.axis('off')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"网络结构图已保存至: {save_path}")

        plt.show()



def main():
    """主函数"""
    print("=" * 60)
    print("贝叶斯网络近似推理算法实现与比较")
    print("=" * 60)

    # 创建网络配置
    config = BayesianNetworkConfig.create_rain_network()

    # 创建实验运行器
    runner = ExperimentRunner(config)

    # 定义查询和证据
    query_var = 'Rain'
    evidence = {'Sprinkler': True, 'WetGrass': True}

    # 运行多个不同采样次数的实验
    sample_sizes = [1000, 5000, 10000, 50000]
    experiment_results = []

    for n in sample_sizes:
        result = runner.run_single_experiment(query_var, evidence, n)
        experiment_results.append(result)

    # 运行收敛性实验
    convergence_results = runner.run_convergence_experiment(query_var, evidence, max_samples=10000, step=200)

    # 可视化
    visualizer = Visualizer()

    # 绘制网络结构
    visualizer.plot_network_structure(config)

    # 绘制收敛性图
    visualizer.plot_convergence(convergence_results)

if __name__ == "__main__":
    # 创建输出目录
    Path("reports").mkdir(exist_ok=True)

    # 运行主程序
    main()