# Render.com deployment
web: gunicorn app:app

# Railway deployment  
web: gunicorn --bind 0.0.0.0:$PORT app:app

# Heroku deployment
web: gunicorn app:app --log-file=-