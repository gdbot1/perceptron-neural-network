from torchvision import datasets, transforms
import numpy as np

#Пiдвантажую датасет (train=True - датасет для навчання)
train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True
)

#784 x 16 x 16 x 10

#Ширина слоїв моделi
INPUT_LAYER = 784 #Вхiдний шар
MIDDLE_LAYERS = 16 #Два промiжних шари
OUTPUT_LAYER = 10 #Кiнцевий шар

era = 100 #Кiлькiсть епох (повторень циклу навчання) 

learning_rate = 0.00005 #Швидкiсть навчання

#Запокнюю матицi вагiв випадково
W1 = np.random.randn(INPUT_LAYER, MIDDLE_LAYERS) * np.sqrt(2. / INPUT_LAYER)
W2 = np.random.randn(MIDDLE_LAYERS, MIDDLE_LAYERS) * np.sqrt(2. / MIDDLE_LAYERS)
W3 = np.random.randn(MIDDLE_LAYERS, OUTPUT_LAYER) * np.sqrt(2. / MIDDLE_LAYERS)

#Заповнюю вектори bias нулями
b1 = np.zeros((1, MIDDLE_LAYERS))
b2 = np.zeros((1, MIDDLE_LAYERS))
b3 = np.zeros((1, OUTPUT_LAYER))

indices = np.arange(20000) #Список iндексiв (Щоб при нових ерах мiшати датасет)

def relu(t): #Функцiя активацiї
    return np.maximum(0, t) #Поелементний виклик max

def relu_deriv(t): #Первiсна ReLU
    return (t >= 0).astype(float)

def softmax(t): #Функцiя softmax, що переводить довiльний вектор в вектор ймовiрностей
    t_max = np.max(t, axis=1, keepdims=True)
    out = np.exp(t - t_max)
    return out / np.sum(out, axis=1, keepdims=True)

def to_full(y, num_classes): #Представлення правильної вiдповiдi у виглядi вектору (y)
    y_full = np.zeros((1, num_classes))
    y_full[0, y] = 1
    return y_full


def learning(x, y : int): #Одна iтерацiя навчання
    global W1, b1, W2, b2, W3, b3 #Задаю глобальнi змiннi, щоб функцiя не створювала новi матрицi, а працювала з iснуючими
    
    #Forward propagation
    t1 = x @ W1 + b1 #Виконную афiннi перетворення над вхiдним шаром
    h1 = relu(t1) #Виконую функцiю активацiї
        
    t2 = h1 @ W2 + b2 #Виконную афiннi перетворення над минулим шаром
    h2 = relu(t2) #Виконую функцiю активацiї

    t3 = h2 @ W3 + b3 #Виконную афiннi перетворення над останнiм шаром
    #Функцiю активацiї не виконую
    
    z = softmax(t3) #Знаходжу вектор ймовiрностей

    #Back propogation
    y_full = to_full(y, OUTPUT_LAYER) #Знаходжу вектор правильної вповiдi на основi iндексу y

    #Усi значення з Ford propogation - це константи
    #Одразу знаходжу t, оскiльки на останньому кроцi функцiя активацiї не використовувалась 
    dE_dt3 = z - y_full #Знаходжу первiсну по t3 (останнiй шар) 
    dE_dW3 = h2.T @ dE_dt3 #Знаходжу первiсну первiсну по матрицi вагiв 3 шару
    dE_db3 = dE_dt3 #Знаходжу первiну по вектору зсуву b 3 шару
    dE_dh2 = dE_dt3 @ W3.T #Знаходжу первiну по елементу, що веде у минулий (2) шар

    dE_dt2 = dE_dh2 * relu_deriv(t2) #Знаходжу первiсну по t2
    dE_dW2 = h1.T @ dE_dt2 #Знаходжу первiсну первiсну по матрицi вагiв 2 шару
    dE_db2 = dE_dt2 #Знаходжу первiну по вектору зсуву b 2 шару
    dE_dh1 = dE_dt2 @ W2.T #Знаходжу первiну по елементу, що веде у минулий (1) шар

    dE_dt1 = dE_dh1 * relu_deriv(t1) #Знаходжу первiсну по t1
    dE_dW1 = x.T @ dE_dt1 #Знаходжу первiсну первiсну по матрицi вагiв 1 шару
    dE_db1 = dE_dt1 #Знаходжу первiну по вектору зсуву b 1 шару
    #Первiсну по X я не знаходжу, оскiльки цi первiснi (по h) шукаються лише для доступу до минулого шару, але за X нiчого немає
    
    #Update
    #Градiєнт має вигляд: {dE_dW3, dE_dt3, dE_dW2, dE_db2, dE_dW1, dE_db1}, отже треба зсунути усi компоненти
    #У виглядi градiєнту зсувати не зручно, тому зроблю це, як зсув матриць та векторiв:
    W1 = W1 - learning_rate * dE_dW1 #Зсув по W1
    b1 = b1 - learning_rate * dE_db1 #Зсув по b1

    W2 = W2 - learning_rate * dE_dW2 #Зсув по W2
    b2 = b2 - learning_rate * dE_db2 #Зсув по b2

    W3 = W3 - learning_rate * dE_dW3 #Зсув по W1
    b3 = b3 - learning_rate * dE_db3 #Зсув по b1

#Iтероване навчання
for current_era in range(era):
    np.random.shuffle(indices) #Перемiшую iндексы, щоб в новiй епозi нейронна мережа не звикала до шумiв
    
    print(f"Current era: {current_era}/{era}") #Поточна епоха навчання
    
    for i in indices:
        image, label = train_dataset[i] #Отримую данi про батч

        pixels = np.array(image) #Переводжу його в матрицю

        x = pixels.flatten().astype(float) / 255.0 #Переводжу в массив та нормалiзую, щоб значення пiкселiв були вiд 0 до 1
        x = x.reshape(1, INPUT_LAYER) #Перевторюю массив в матрицю-рядок (вектор)
        
        learning(x, label) #Роблю iтерацiю навчання. Тут label - це y

#Зберiгаю результат навчання в файл, щоб не перенавчати мережу кожного разу 
np.savez("weights.npz", W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3)
print("Ваги збереженi в файлi 'weights.npz'")
