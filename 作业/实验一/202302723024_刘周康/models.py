from torch import no_grad, stack
from torch.utils.data import DataLoader
from torch.nn import Module


"""
Functions you should use.
Please avoid importing any other functions or modules.
Your code will not pass if the gradescope autograder detects any changed imports
"""
import torch
from torch.nn import Parameter, Linear
from torch import optim, tensor, tensordot, ones, matmul
from torch.nn.functional import cross_entropy, relu, mse_loss, softmax
from torch import movedim


"""
在开始本部分之前，请确保已安装PyTorch、NumPy和Matplotlib！

在本部分中，您将实现一个二元感知器。您的任务是完成 models.py 中 PerceptronModel 类的实现。

对于感知器，输出标签将为 1 或 -1，这意味着数据集中的数据点 (x, y) 将具有 y 为 torch.Tensor 类型，其元素值为 1 或 -1。

具体任务包括：

实现init(self, dimensions)函数。该函数需初始化PerceptronModel中的权重参数。请注意：必须确保通过dimensions参数将权重变量保存为维度为1的Parameter()对象，以便自动评分系统和PyTorch识别该权重为模型参数。
实现 run(self, x) 方法。该方法需计算存储的权重向量与给定输入的点积，并返回 Tensor 对象。
实现 get_prediction(self, x) 方法，当点积值非负时返回 1，否则返回 -1。
编写 train(self) 方法。该方法需循环遍历数据集，对分类错误的样本进行更新。当完整遍历数据集且无误判时，即达到 100% 训练准确率，训练可终止。
幸运的是，Pytorch 提供了便捷的张量运算接口。若需按张量方向与常量幅度更新权重，可采用以下方式：self.w += direction * magnitude
本题及后续所有题目中，DataLoader返回的每批数据均为字典形式：{‘x’:features, ‘label’:label}，其中label即基于特征需预测的值。
"""

class PerceptronModel(Module):
    def __init__(self, dimensions):
        """
        Initialize a new Perceptron instance.

        A perceptron classifies data points as either belonging to a particular
        class (+1) or not (-1). `dimensions` is the dimensionality of the data.
        For example, dimensions=2 would mean that the perceptron must classify
        2D points.

        In order for our autograder to detect your weight, initialize it as a 
        pytorch Parameter object as follows:

        Parameter(weight_vector)

        where weight_vector is a pytorch Tensor of dimension 'dimensions'

        
        Hint: You can use ones(dim) to create a tensor of dimension dim.

        初始化一个新的感知器实例。

        感知器将数据点分类为属于特定类别（+1）或不属于（-1）。`dimensions`表示数据的维度。例如，dimensions=2表示感知器需对二维点进行分类。

        为使自动评分系统识别权重，请按以下方式将其初始化为PyTorch参数对象：

        Parameter(weight_vector)

        其中weight_vector是维度为'dimensions'的PyTorch张量


        提示：可使用ones(dim)创建维度为dim的张量。
        """
        super(PerceptronModel, self).__init__()
        "*** YOUR CODE HERE ***"
        self.w = Parameter(ones(1, dimensions)) #将权重初始化为(1，dimensions)维度的全1张量

        

    def get_weights(self):
        """
        Return a Parameter instance with the current weights of the perceptron.
        """
        return self.w

    def run(self, x):
        """
        Calculates the score assigned by the perceptron to a data point x.

        Inputs:
            x: a node with shape (1 x dimensions)
        Returns: a node containing a single number (the score)

        The pytorch function `tensordot` may be helpful here.

        计算感知器对数据点 x 分配的评分。

        输入：
            x：一个形状为 (1 x 维度) 的节点
        返回：一个包含单个数字（评分）的节点

        Pytorch 的 `tensordot` 函数在此可能有所帮助。
        """
        "*** YOUR CODE HERE ***"
        return tensordot(x, self.w) #计算矩阵的点积并返回张量
        

    def get_prediction(self, x):
        """
        Calculates the predicted class for a single data point `x`.

        Returns: 1 or -1

        计算单个数据点 `x` 的预测类别。

        返回值：1 或 -1
        """
        "*** YOUR CODE HERE ***"
        score = self.run(x)
        if score >= 0:
            return 1
        else:
            return -1



    def train(self, dataset):
        """
        Train the perceptron until convergence.
        You can iterate through DataLoader in order to 
        retrieve all the batches you need to train on.

        Each sample in the dataloader is in the form {'x': features, 'label': label} where label
        is the item we need to predict based off of its features.

        训练感知器直至收敛。
        可通过迭代DataLoader获取所有用于训练的批次数据。

        数据加载器中的每个样本均采用{‘x’: 特征集, ‘label’: 标签}形式，其中标签
        即基于特征集需预测的对象。
        """        
        with no_grad(): #使得tensor的requires_grad都自动设置为False。
            dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
            "*** YOUR CODE HERE ***"

            while True:
                flag = True
                for batch in dataloader:
                    x = batch["x"]
                    label = batch["label"]
                    pred = self.get_prediction(x)
                    if pred != label:
                        flag = False
                        self.w += label * x
                if flag == True:
                    break


"""
你需要完成 models.py 中 RegressionModel 类的实现。对于此问题，相对简单的架构即可满足需求（架构建议请参阅神经网络技巧）。损失函数采用mse_loss。

具体任务包括：

实现RegressionModel.__init__并完成必要初始化
实现RegressionModel.run（PyTorch中对应forward）方法，返回表示模型预测结果的batch_size×1节点
实现RegressionModel.get_loss方法，用于根据输入数据和目标输出计算损失值。注意该方法接收输入张量而非预测结果，因此需先将x数据通过网络处理后再调用损失函数。
实现RegressionModel.train方法，使用基于梯度的更新机制训练模型。
本任务仅提供单一数据集划分（即仅含训练数据，无验证集或测试集）。若模型在数据集所有样本上的平均损失值达到0.02或更优，则可获得满分。可使用训练损失判断何时停止训练。请注意模型训练过程应耗时数分钟。
"""

class RegressionModel(Module):
    """
    A neural network model for approximating a function that maps from real
    numbers to real numbers. The network should be sufficiently large to be able
    to approximate sin(x) on the interval [-2pi, 2pi] to reasonable precision.

    一种用于逼近实数到实数映射函数的神经网络模型。该网络应足够大，能够以合理精度逼近区间[-2π, 2π]上的sin(x)函数。
    """
    def __init__(self):
        # Initialize your model parameters here
        "*** YOUR CODE HERE ***"
        super().__init__()
        self.input_tensor1 = Linear(1, 360) #输入特征数为1，输出特征数为360
        self.input_tensor2 = Linear(360, 1) #输入特征数为360，输出特征数为1
        self.relu = relu #使用relu激活函数

    def forward(self, x):
        """
        Runs the model for a batch of examples.

        Inputs:
            x: a node with shape (batch_size x 1)
        Returns:
            A node with shape (batch_size x 1) containing predicted y-values

        对一批示例运行模型。

        输入：
            x：形状为 (batch_size x 1) 的节点
        返回：
            形状为 (batch_size x 1) 的节点，包含预测的 y 值
        """
        "*** YOUR CODE HERE ***"

        x = self.relu(self.input_tensor1(x))
        yhat = self.input_tensor2(x)

        return yhat

    
    def get_loss(self, x, y):
        """
        Computes the loss for a batch of examples.

        Inputs:
            x: a node with shape (batch_size x 1)
            y: a node with shape (batch_size x 1), containing the true y-values
                to be used for training
        Returns: a tensor of size 1 containing the loss

        计算一批示例的损失值。

        输入：
            x：形状为 (batch_size x 1) 的节点
            y：形状为 (batch_size x 1) 的节点，包含用于训练的真实 y 值
        返回：一个大小为 1 的张量，包含损失值
        """
        "*** YOUR CODE HERE ***"
        yhat = self.forward(x)
        loss= mse_loss(y, yhat)
        return loss
 
        

    def train(self, dataset):
        """
        Trains the model.

        In order to create batches, create a DataLoader object and pass in `dataset` as well as your required 
        batch size. You can look at PerceptronModel as a guideline for how you should implement the DataLoader

        Each sample in the dataloader object will be in the form {'x': features, 'label': label} where label
        is the item we need to predict based off of its features.

        Inputs:
            dataset: a PyTorch dataset object containing data to be trained on

        训练模型。

        要创建批次，请创建一个DataLoader对象，并传入`dataset`以及所需的批次大小。可参考PerceptronModel实现DataLoader的具体方式

        数据加载器对象中的每个样本将采用{‘x’: 特征集, ‘label’: 标签}形式，其中标签是根据特征集需要预测的对象。

        输入参数：
            dataset：包含待训练数据的PyTorch数据集对象
            
        """
        "*** YOUR CODE HERE ***"
        dataloader = DataLoader(dataset, batch_size = 30, shuffle = True)
        optimizer = optim.Adam(self.parameters(), lr = 0.001)
        epochs = 1000

        for _ in range(epochs):
            for batch in dataloader:
                S = batch["x"]
                label = batch["label"]
                optimizer.zero_grad()
                loss = self.get_loss(S, label)
                loss.backward()
                optimizer.step()
            


"""
对于这个问题，你将训练一个网络来分类MNIST数据集中的手写数字。

每个数字尺寸为28×28像素，其数值存储在一个784维的浮点数向量中。我们提供的每个输出都是一个10维向量，除对应正确数字类别的位为1外，其余位置均为0。

请在models.py中完成DigitClassificationModel类的实现。DigitClassificationModel.run()的返回值应为batch_size×10的节点数组，其中数值越高表示该数字属于特定类别（0-9）的概率越大。损失函数应采用交叉熵，且网络末层线性层不得使用ReLU激活函数。

本题与Q4均包含训练集、验证集和测试集。可通过dataset.get_validation_accuracy()计算模型验证准确率，该指标有助于判断是否终止训练。测试集将由自动评分系统使用。

要获得本题分数，您的模型在测试集上需达到至少97%的准确率。参考标准：我们的官方实现经过约5轮训练后，在验证数据集上能稳定达到98%准确率。请注意：测试评分依据测试集准确率，而您仅能获取验证集准确率——因此即使验证准确率达到97%门槛，若测试准确率未达标仍可能导致测试失败。建议将验证准确率的训练终止阈值设定得稍高，例如97.5%或98%。
"""

class DigitClassificationModel(Module):
    """
    A model for handwritten digit classification using the MNIST dataset.

    Each handwritten digit is a 28x28 pixel grayscale image, which is flattened
    into a 784-dimensional vector for the purposes of this model. Each entry in
    the vector is a floating point number between 0 and 1.

    The goal is to sort each digit into one of 10 classes (number 0 through 9).

    (See RegressionModel for more information about the APIs of different
    methods here. We recommend that you implement the RegressionModel before
    working on this part of the project.)

    基于MNIST数据集的手写数字分类模型。

    每个手写数字均为28x28像素的灰度图像，在本模型中被展平为784维向量。向量中的每个元素均为0至1之间的浮点数。

    目标是将每个数字分类到10个类别（数字0至9）中。

    （有关不同方法的API详情，请参阅RegressionModel。建议在实施本项目部分之前先实现RegressionModel。）
    """
    def __init__(self):
        # Initialize your model parameters here
        super().__init__()
        input_size = 28 * 28
        output_size = 10
        "*** YOUR CODE HERE ***"
        mid_size = 128
        self.input_tensor1 = Linear(input_size, mid_size)
        self.input_tensor2 = Linear(mid_size, output_size)
        self.relu = relu



    def run(self, x):
        """
        Runs the model for a batch of examples.

        Your model should predict a node with shape (batch_size x 10),
        containing scores. Higher scores correspond to greater probability of
        the image belonging to a particular class.

        Inputs:
            x: a tensor with shape (batch_size x 784)
        Output:
            A node with shape (batch_size x 10) containing predicted scores
                (also called logits)

        对一批示例运行模型。

        您的模型应预测一个形状为 (batch_size x 10) 的节点，
        其中包含评分。评分越高，图像属于特定类别的概率就越大。

        输入：
            x：形状为(batch_size x 784)的张量
        输出：
            形状为(batch_size x 10)的节点，包含预测分数
                （亦称logits）
        """
        """ YOUR CODE HERE """
        mid = self.relu(self.input_tensor1(x))
        yhat = self.input_tensor2(mid)
        return yhat

 

    def get_loss(self, x, y):
        """
        Computes the loss for a batch of examples.

        The correct labels `y` are represented as a tensor with shape
        (batch_size x 10). Each row is a one-hot vector encoding the correct
        digit class (0-9).

        Inputs:
            x: a node with shape (batch_size x 784)
            y: a node with shape (batch_size x 10)
        Returns: a loss tensor

        计算一批样本的损失值。

        正确标签 `y` 以张量形式表示，其形状为
        (batch_size x 10)。每行是一个one-hot向量，编码正确的
        数字类别（0-9）。

        输入：
            x：形状为 (batch_size x 784) 的节点
            y：形状为 (batch_size x 10) 的节点
        返回：损失张量
        """
        """ YOUR CODE HERE """
        yhat = self.run(x)
        loss = cross_entropy(yhat, y)
        return loss
    
        

    def train(self, dataset):
        """
        Trains the model.
        """
        """ YOUR CODE HERE """
        dataloader = DataLoader(dataset, batch_size = 30, shuffle = True)
        optimizer = optim.Adam(self.parameters(), lr = 0.001)
        epochs = 50

        for _ in range(epochs):
            for batch in dataloader:
                x = batch["x"]
                label = batch["label"]
                loss = self.get_loss(x, label)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if dataset.get_validation_accuracy() >= 0.975:
                break



class LanguageIDModel(Module):
    """
    A model for language identification at a single-word granularity.

    (See RegressionModel for more information about the APIs of different
    methods here. We recommend that you implement the RegressionModel before
    working on this part of the project.)
    """
    def __init__(self):
        # Our dataset contains words from five different languages, and the
        # combined alphabets of the five languages contain a total of 47 unique
        # characters.
        # You can refer to self.num_chars or len(self.languages) in your code
        self.num_chars = 47
        self.languages = ["English", "Spanish", "Finnish", "Dutch", "Polish"]
        super(LanguageIDModel, self).__init__()
        "*** YOUR CODE HERE ***"


    def run(self, xs):
        """
        Runs the model for a batch of examples.

        Although words have different lengths, our data processing guarantees
        that within a single batch, all words will be of the same length (L).

        Here `xs` will be a list of length L. Each element of `xs` will be a
        tensor with shape (batch_size x self.num_chars), where every row in the
        array is a one-hot vector encoding of a character. For example, if we
        have a batch of 8 three-letter words where the last word is "cat", then
        xs[1] will be a tensor that contains a 1 at position (7, 0). Here the
        index 7 reflects the fact that "cat" is the last word in the batch, and
        the index 0 reflects the fact that the letter "a" is the inital (0th)
        letter of our combined alphabet for this task.

        Your model should use a Recurrent Neural Network to summarize the list
        `xs` into a single tensor of shape (batch_size x hidden_size), for your
        choice of hidden_size. It should then calculate a tensor of shape
        (batch_size x 5) containing scores, where higher scores correspond to
        greater probability of the word originating from a particular language.

        Inputs:
            xs: a list with L elements (one per character), where each element
                is a node with shape (batch_size x self.num_chars)
        Returns:
            A node with shape (batch_size x 5) containing predicted scores
                (also called logits)
        """
        "*** YOUR CODE HERE ***"

    
    def get_loss(self, xs, y):
        """
        Computes the loss for a batch of examples.

        The correct labels `y` are represented as a node with shape
        (batch_size x 5). Each row is a one-hot vector encoding the correct
        language.

        Inputs:
            xs: a list with L elements (one per character), where each element
                is a node with shape (batch_size x self.num_chars)
            y: a node with shape (batch_size x 5)
        Returns: a loss node
        """
        "*** YOUR CODE HERE ***"
        

    def train(self, dataset):
        """
        Trains the model.

        Note that when you iterate through dataloader, each batch will returned as its own vector in the form
        (batch_size x length of word x self.num_chars). However, in order to run multiple samples at the same time,
        get_loss() and run() expect each batch to be in the form (length of word x batch_size x self.num_chars), meaning
        that you need to switch the first two dimensions of every batch. This can be done with the movedim() function 
        as follows:

        movedim(input_vector, initial_dimension_position, final_dimension_position)

        For more information, look at the pytorch documentation of torch.movedim()
        """
        "*** YOUR CODE HERE ***"

"""
在训练神经网络时，常常需要使用比简单线性层更高级的层。卷积层就是一种常见的层类型。卷积层能更轻松地在训练多维输入时考虑空间信息。例如，考虑以下输入：
 
若采用与问题2类似的线性层，需将输入数据展平为以下形式才能输入神经网络：

但在某些问题中，例如图像分类，若能看到原始二维形态，识别图像内容会容易得多。此时卷积层便发挥作用。

相较于将权重设为一维向量，二维卷积层会将权重存储为二维矩阵：

当输入数据时，该层会将输入矩阵与输出矩阵进行卷积运算。完成卷积后，卷积神经网络可将卷积层输出转换为一维数据，经由线性层处理后生成最终输出。

有时在进行卷积运算时，会用 
0
填充输入矩阵，以确保输出矩阵与输入矩阵尺寸一致。但本题中无需此操作。因此，输出矩阵的尺寸应小于输入矩阵。

你的任务是首先在models.py中实现Convolve函数。该函数接收输入矩阵和权重矩阵，并对两者进行卷积运算。请注意：输入矩阵始终大于权重矩阵，且每次仅传递一个输入矩阵，因此无需确保函数能同时处理多个输入。

完成上述操作后，请在models.py中实现DigitConvolutionalModel()类。此处可复用第3题的大部分代码。

自动评分系统将首先验证卷积函数是否正确计算矩阵卷积结果，随后测试模型在高度简化的子集MNIST数据集上能否达到80%的准确率。由于本题重点考察您编写的Convolve()函数，模型训练速度应相对较快。

本题中卷积网络运行速度可能稍慢，这是预料之中的情况——Pytorch等库会通过优化加速卷积运算。但由于我们提供了简化版的MNIST数据集用于训练，这不会影响您的最终评分。

模型提示：我们已为您实现卷积层并将其展平。您可将展平后的矩阵视为常规一维输入，通过线性层进行处理。仅需少量层级即可达到80%的准确率。

"""

def Convolve(input: tensor, weight: tensor):
    """
    Acts as a convolution layer by applying a 2d convolution with the given inputs and weights.
    DO NOT import any pytorch methods to directly do this, the convolution must be done with only the functions
    already imported.

    There are multiple ways to complete this function. One possible solution would be to use 'tensordot'.
    If you would like to index a tensor, you can do it as such:

    tensor[y:y+height, x:x+width]

    This returns a subtensor who's first element is tensor[y,x] and has height 'height, and width 'width'

    作为卷积层，通过给定输入和权重应用二维卷积。
    请勿导入任何PyTorch方法直接实现此功能，卷积操作必须仅使用已导入的函数完成。

    实现此功能有多种途径。一种可行方案是使用'tensordot'。
    若需对张量进行索引，可采用如下方式：

    tensor[y:y+height, x:x+width]

    该操作将返回子张量，其首元素为tensor[y,x]，高度为'height'，宽度为'width'。
    """
    input_tensor_dimensions = input.shape
    weight_dimensions = weight.shape
    Output_Tensor = tensor(())
    "*** YOUR CODE HERE ***"
    output_dimensions = [input_tensor_dimensions[i] - weight_dimensions[i] + 1 for i in range(2)]
    Output_Tensor = ones(output_dimensions)
    for y in range(output_dimensions[0]):
        for x in range(output_dimensions[1]):
            i = input[y:y+weight_dimensions[0], x:x+weight_dimensions[1]]
            Output_Tensor[y,x] = tensordot(i, weight)


    
    "*** End Code ***"
    return Output_Tensor



class DigitConvolutionalModel(Module):
    """
    A model for handwritten digit classification using the MNIST dataset.

    This class is a convolutational model which has already been trained on MNIST.
    if Convolve() has been correctly implemented, this model should be able to achieve a high accuracy
    on the mnist dataset given the pretrained weights.

    Note that this class looks different from a standard pytorch model since we don't need to train it
    as it will be run on preset weights.

    基于MNIST数据集的手写数字分类模型。

    该类为卷积模型，已在MNIST数据集上完成预训练。
    若Convolve()方法实现正确，该模型应能凭借预训练权重
    在MNIST数据集上实现高识别精度。

    需注意此类与标准PyTorch模型存在差异，因其无需训练
    即可基于预设权重直接运行。
    """
    

    def __init__(self):
        # Initialize your model parameters here
        super().__init__()
        output_size = 10

        self.convolution_weights = Parameter(ones((3, 3)))
        """ YOUR CODE HERE """
        input_dimensions = 26 * 26
        self.input_tensor = Linear(input_dimensions, output_size)



    def run(self, x):
        return self(x)
 
    def forward(self, x):
        """
        The convolutional layer is already applied, and the output is flattened for you. You should treat x as
        a regular 1-dimentional datapoint now, similar to the previous questions.

        卷积层已应用完毕，输出结果已为您展平。现在您应将x视为常规的一维数据点，与之前的问题类似。
        """
        x = x.reshape(len(x), 28, 28)
        x = stack(list(map(lambda sample: Convolve(sample, self.convolution_weights), x)))
        x = x.flatten(start_dim=1)
        """ YOUR CODE HERE """
        x = self.input_tensor(x)
        return x

    def get_loss(self, x, y):
        """
        Computes the loss for a batch of examples.

        The correct labels `y` are represented as a tensor with shape
        (batch_size x 10). Each row is a one-hot vector encoding the correct
        digit class (0-9).

        Inputs:
            x: a node with shape (batch_size x 784)
            y: a node with shape (batch_size x 10)
        Returns: a loss tensor

        计算一批样本的损失值。

        正确标签 `y` 以张量形式表示，其形状为
        (batch_size x 10)。每行是一个one-hot向量，编码正确的
        数字类别（0-9）。

        输入：
            x：形状为 (batch_size x 784) 的节点
            y：形状为 (batch_size x 10) 的节点
        返回：损失张量
        """
        """ YOUR CODE HERE """
        yhat = self.run(x)
        loss = cross_entropy(yhat, y)
        return loss
     
        

    def train(self, dataset):
        """
        Trains the model.
        """
        """ YOUR CODE HERE """
        dataloader = DataLoader(dataset, batch_size = 30, shuffle = True)
        optimizer = optim.Adam(self.parameters(), lr = 0.001)
        epochs = 50
        for _ in range(epochs):
            for batch in dataloader:
                x = batch["x"]
                y = batch["label"]
                optimizer.zero_grad()
                loss = self.get_loss(x, y)
                loss.backward()
                optimizer.step()
                if dataset.get_validation_accuracy() >= 0.95:
                    return


class Attention(Module):
    def __init__(self, layer_size, block_size):
        super().__init__()
        """
        All the layers you should use are defined here.

        In order to pass the autograder, make sure each linear layer matches up with their corresponding matrix,
        ie: use self.k_layer to generate the K matrix.
        """
        self.k_layer = Linear(layer_size, layer_size)
        self.q_layer = Linear(layer_size, layer_size)
        self.v_layer = Linear(layer_size,layer_size)

        #Masking part of attention layer
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size))
                                     .view(1, 1, block_size, block_size))
       
        self.layer_size = layer_size


    def forward(self, input):
        """
        Applies the attention mechanism to input. All necessary layers have 
        been defined in __init__()

        In order to apply the causal mask to a given matrix M, you should update
        it as such:
    
        M = M.masked_fill(self.mask[:,:,:T,:T] == 0, float('-inf'))[0]

        For the softmax activation, it should be applied to the last dimension of the input,
        Take a look at the "dim" argument of torch.nn.functional.softmax to figure out how to do this.
        """
        B, T, C = input.size()

        """YOUR CODE HERE"""

     