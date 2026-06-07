import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'soa_apps'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Web bartender UI assets (served by bartender_web).
        (os.path.join('share', package_name, 'web'),
            glob('web/*.html') + glob('web/*.jsx')),
        (os.path.join('share', package_name, 'web', 'illustrations'),
            glob('web/illustrations/*.png')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ubuntu',
    maintainer_email='42076119+htchr@users.noreply.github.com',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'go_to_joint_states = soa_apps.go_to_joint_states:main',
            'go_to_drink = soa_apps.go_to_drink:main',
            'bartender_ui = soa_apps.bartender_ui:main',
            'bartender_web = soa_apps.bartender_web:main',
        ],
    },
)
