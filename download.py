import urllib.request
urls = [
    'https://raw.githubusercontent.com/andrewssobral/vehicle_detection_haarcascades/master/cars.xml',
    'https://raw.githubusercontent.com/nachi-hebbar/Car-Detection/master/cars.xml',
    'https://raw.githubusercontent.com/shaan1505/Car-And-Pedestrian-Tracker/master/cars.xml',
    'https://gist.githubusercontent.com/199911/2005423f0d0684f1eb8c/raw/02c34d31481f33f6dc2ecfa821cbccaac58cccfe/cars.xml'
]
for u in urls:
    try:
        urllib.request.urlretrieve(u, 'cars.xml')
        print('Downloaded from', u)
        break
    except Exception as e:
        pass
print('Done.')
