import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow.keras.datasets import mnist

tfd = tfp.distributions

# 1. 加载数据并随机选择核心集
(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0
X_train = np.expand_dims(X_train, axis=-1)
X_test = np.expand_dims(X_test, axis=-1)

# 核心集参数
CORESET_SIZE = 1000  # 论文建议O(log N)或O(polylog N)
N_TRAIN = len(X_train)
indices = np.random.choice(N_TRAIN, CORESET_SIZE, replace=False)
X_coreset = X_train[indices]
y_coreset = tf.keras.utils.to_categorical(y_train[indices], 10)

# 2. 定义核心集权重变量（初始化为1）
coreset_weights = tf.Variable(
    initial_value=tf.ones(CORESET_SIZE, dtype=tf.float32),
    trainable=True,
    constraint=lambda x: tf.clip_by_value(x, 0, 1e6)  # 权重非负
)

# 3. 修改损失函数以使用核心集
def coreset_loss(y_true, y_pred):
    # 加权交叉熵损失
    per_sample_loss = tf.keras.losses.categorical_crossentropy(y_true, y_pred)
    return tf.reduce_mean(coreset_weights * per_sample_loss)

# 4. 构建贝叶斯模型（与之前相同）
def build_bayesian_cnn(input_shape, num_classes):
    inputs = tf.keras.Input(shape=input_shape)
    # ...（与之前相同的模型结构）
    return tf.keras.Model(inputs=inputs, outputs=outputs)

model = build_bayesian_cnn((28, 28, 1), 10)

# 5. 使用Hot DoG优化器（同时优化模型参数和核心集权重）
optimizer = HotDoG(r=0.001)
model.compile(optimizer=optimizer, loss=coreset_loss, metrics=['accuracy'])

# 6. 训练循环（需自定义以包含MCMC采样）
print("训练核心集贝叶斯CNN...")
for epoch in range(5):
    print(f"\nEpoch {epoch+1}/5")
    
    # a. 用当前核心集权重训练模型
    model.fit(X_coreset, y_coreset, batch_size=64, verbose=1)
    
    # b. MCMC采样更新核心集权重（简化版）
    with tf.GradientTape() as tape:
        preds = model(X_coreset)
        loss = coreset_loss(y_coreset, preds)
    grads = tape.gradient(loss, [coreset_weights])
    optimizer.apply_gradients(zip(grads, [coreset_weights]))
    
    # c. 打印核心集权重统计信息
    print(f"核心集权重 - 均值: {np.mean(coreset_weights.numpy()):.3f}, "
          f"最大值: {np.max(coreset_weights.numpy()):.3f}, "
          f"非零比例: {np.mean(coreset_weights.numpy() > 0.1):.2%}")

# 7. 评估完整测试集
test_probs = np.stack([model.predict(X_test) for _ in range(10)])  # 蒙特卡洛采样
test_preds = np.mean(test_probs, axis=0)
test_accuracy = np.mean(np.argmax(test_preds, axis=1) == np.argmax(y_test, axis=1))
print(f"\n测试准确率: {test_accuracy:.4f}")
