import urllib.request
import os
import ssl

# Вимикаємо перевірку SSL
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

folder = "mnist_dataset"
if not os.path.exists(folder):
    os.makedirs(folder)

# Нові посилання з іншого стабільного джерела
urls = {
    "mnist_train.csv": "https://www.python-course.eu/data/mnist/mnist_train.csv",
    "mnist_test.csv": "https://www.python-course.eu/data/mnist/mnist_test.csv"
}

# Резервні посилання (якщо перші не спрацюють)
backups = {
    "mnist_train.csv": "https://media.githubusercontent.com/media/pjreddie/mnist-csv-data/master/mnist_train.csv",
    "mnist_test.csv": "https://media.githubusercontent.com/media/pjreddie/mnist-csv-data/master/mnist_test.csv"
}

headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}

def download_file(url, path):
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, context=ctx) as response, open(path, 'wb') as out_file:
        data = response.read()
        out_file.write(data)

for filename, url in urls.items():
    filepath = os.path.join(folder, filename)
    if not os.path.exists(filepath):
        print(f"Завантаження {filename}...")
        try:
            download_file(url, filepath)
            print(f"Готово: {filename}")
        except Exception as e:
            print(f"Перша спроба для {filename} невдала: {e}")
            try:
                print(f"Спроба завантажити з резервного джерела для {filename}...")
                download_file(backups[filename], filepath)
                print(f"Готово (резерв): {filename}")
            except Exception as e2:
                print(f"Повна невдача для {filename}: {e2}")
    else:
        print(f"Файл {filename} вже існує.")
