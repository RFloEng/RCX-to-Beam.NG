"""Environment SimObjects: LevelInfo, TimeOfDay, ScatterSky, CloudLayer, Precipitation, ForestWindEmitter.

Classic fields, 0.34-0.40. Field spellings follow working generators (World-to-BeamNG
environment_defaults.json, mapng, earth2road).
"""

from __future__ import annotations

CLOUD_TEXTURE = "art/skies/clouds/clouds_normal_displacement.png"   # global asset shipped with the game


def level_info(visible_distance=4000.0, fog_density=0.0001, fog_color=(0.65, 0.72, 0.8, 1.0)) -> dict:
    return {"class": "LevelInfo", "name": "theLevelInfo", "canvasClearColor": [0, 0, 0, 255],
            "gravity": -9.81, "nearClip": 0.1, "visibleDistance": visible_distance,
            "fogDensity": fog_density, "fogDensityOffset": 0, "fogAtmosphereHeight": 1000,
            "fogColor": list(fog_color), "globalEnviromentMap": "BNG_Sky_02_cubemap"}


def time_of_day(time=0.1, play=False, latitude=None, longitude=None, date=None, day_length=1800,
                utc_offset=None) -> dict:
    """time: 0 = noon, 0.25 = dusk, 0.5 = midnight, 0.75 = dawn."""
    o = {"class": "TimeOfDay", "name": "tod", "time": time, "startTime": time, "play": play,
         "dayLength": day_length, "axisTilt": 23.44, "version": 2}
    if latitude is not None:
        o["latitude"] = latitude
    if longitude is not None:
        o["longitude"] = longitude
    if date:
        o.update({"year": date[0], "month": date[1], "day": date[2]})
    if utc_offset:
        o["utcOffset"] = utc_offset
    return o


def scatter_sky(mie_scattering=0.0004, sun_scale=None) -> dict:
    """ScatterSky with the values BeamNG's own levels use (driver_training): warm sun / ambient scales, a blue colourize and
    the default sky gradients. Black colourize + 10x more mie scattering made levels look washed out."""
    g = "art/sky_gradients/default/"
    return {"class": "ScatterSky", "name": "sunsky", "skyBrightness": 40,
            "sunScale": list(sun_scale) if sun_scale else [0.996078, 0.831373, 0.729412, 1], "sunScaleGradientFile": g + "gradient_sunscale.png",
            "ambientScale": [1, 0.894118, 0.780392, 1], "ambientScaleGradientFile": g + "gradient_ambient.png",
            "fogScale": [0.396078, 0.666667, 1, 1], "fogScaleGradientFile": g + "gradient_fog.png",
            "colorize": [0.215686, 0.34902, 0.603922, 1], "colorizeGradientFile": g + "gradient_colorize.png",
            "nightGradientFile": g + "gradient_ambient.png", "nightFogGradientFile": g + "gradient_fog.png",
            "nightColor": [0, 0, 0, 1], "nightFogColor": [0, 0, 0, 1], "shadowDarkenColor": [0, 0, 0, 0],
            "occlusionScale": 0.025, "enableFogFallBack": False,
            "rayleighScattering": 0.0035, "mieScattering": mie_scattering, "exposure": 1,
            "flareType": "BNG_Sunflare_3", "flareScale": 5, "nightCubemap": "nightCubemap",
            "useNightCubemap": True, "moonMat": "Moon_Glow_Mat", "shadowDistance": 1600,
            "shadowSoftness": 0.2, "texSize": 1024, "castShadows": True}


def cloud_layer(coverage, wind_speed=0.15, height=8, exposure=1.4) -> dict:
    """A CloudLayer without a texture breaks level loading: texture and 3 Textures are always set."""
    return {"class": "CloudLayer", "name": "clouds", "position": [0, 0, 0], "texture": CLOUD_TEXTURE,
            "Textures": [{"texScale": 1.5, "texSpeed": 0.002, "texDirection": [1, 0]},
                         {"texScale": 2.0, "texSpeed": 0.003, "texDirection": [1, 0]},
                         {"texScale": 3.0, "texSpeed": 0.005, "texDirection": [1, 0]}],
            "coverage": coverage, "exposure": exposure, "height": height, "windSpeed": wind_speed,
            "baseColor": [0.9, 0.9, 0.9, 1]}


def precipitation(num_drops, data_block="rain_medium") -> dict:
    return {"class": "Precipitation", "name": "rain", "position": [0, 0, 0], "dataBlock": data_block,
            "numDrops": int(num_drops), "boxWidth": 16, "boxHeight": 10, "dropSize": 1,
            "minSpeed": 0.4, "maxSpeed": 0.5, "minMass": 4, "maxMass": 5, "splashSize": 0.25,
            "splashMS": 80, "fadeDist": 5, "fadeDistEnd": 10, "useWind": True, "useTurbulence": True}


def forest_wind_emitter(strength) -> dict:
    return {"class": "ForestWindEmitter", "name": "wind", "position": [0, 0, 0], "windEnabled": True,
            "radialEmitter": False, "strength": strength}
