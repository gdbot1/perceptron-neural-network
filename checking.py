from torchvision import datasets, transforms
import numpy as np

#Пiдвантажую датасет (train=False - датасет для перевiрки)
train_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True
)

#Ширина слоїв моделi
INPUT_LAYER = 784 #Вхiдний шар
MIDDLE_LAYERS = 16 #Два промiжних шари
OUTPUT_LAYER = 10 #Кiнцевий шар

def relu(t): #Функцiя активацiї
    return np.maximum(0, t) #Поелементний виклик max

def softmax(t): #Функцiя softmax, що переводить довiльний вектор в вектор ймовiрностей
    t_max = np.max(t, axis=1, keepdims=True)
    out = np.exp(t - t_max)
    return out / np.sum(out, axis=1, keepdims=True)

#Завантажую ваги з файлу (щоб не перевчати при кожному запуску)
weights = np.load("weights.npz")
W1, b1 = weights['W1'], weights['b1']
W2, b2 = weights['W2'], weights['b2']
W3, b3 = weights['W3'], weights['b3']
print(f"Ваги завантаженi iз файлу 'weights.npz'")

def predict(x): #Фукцiя робить прогноз та повертає вектор ймовiрностей
    #Forward propagation
    t1 = x @ W1 + b1 #Виконную афiннi перетворення над вхiдним шаром
    h1 = relu(t1) #Виконую функцiю активацiї
       
    t2 = h1 @ W2 + b2 #Виконную афiннi перетворення над минулим шаром
    h2 = relu(t2) #Виконую функцiю активацiї
    
    t3 = h2 @ W3 + b3 #Виконную афiннi перетворення над останнiм шаром
    #Функцiю активацiї не виконую
    
    return softmax(t3) #Знаходжу вектор ймовiрностей

#Лічильники для статистики
count_all = 0
count_successful = 0

#Тестування буде проводитись на iншому датасетi, який не зустрiчався мережi при навчаннi
for i in range(10000): 
    image, label = train_dataset[i] #Отримую данi про батч

    pixels = np.array(image) #Переводжу його в матрицю
    
    x = pixels.flatten().astype(float) / 255.0 #Переводжу в массив та нормалiзую, щоб значення пiкселiв були вiд 0 до 1
    x = x.reshape(1, INPUT_LAYER) #Перевторюю массив в матрицю-рядок (вектор)

    prediction = np.argmax(predict(x)) #Отримую прогноз, та беру число з найбiльшим процентом

    count_all = count_all + 1 #Збiльшую загальний лiчильник

    if prediction == label: #Якщо вiдповiдь правильна - збiльшую лiчильник правильних вiдповiдей
        count_successful = count_successful + 1

print(f"Вiдсоток правильних вiдповiдей: {count_successful/count_all*100}%")
