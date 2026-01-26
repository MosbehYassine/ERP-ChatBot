import django.db.backends.base.base
from django.db.backends.mysql.features import DatabaseFeatures

def patched_check_database_version_supported(self):
    # Bypass version check for MariaDB 10.4 compatibility with Django 5
    pass

django.db.backends.base.base.BaseDatabaseWrapper.check_database_version_supported = patched_check_database_version_supported

# Disable INSERT ... RETURNING for MariaDB < 10.5
DatabaseFeatures.can_return_columns_from_insert = False
