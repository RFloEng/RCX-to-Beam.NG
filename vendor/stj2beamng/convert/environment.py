"""environment (spec 8.3, 11, 11.1) -> LevelInfo, TimeOfDay, ScatterSky, CloudLayer, Precipitation, wind."""

from __future__ import annotations

import math
from datetime import date as _date, datetime, time as _time

from ..beamng import environment as env
from ..beamng import sea
from .context import G_ENV, G_LEVEL, Ctx

# STJ weather.condition -> (cloud coverage 0..1, precipitation mm/h, visibility m or None). Rough guesses.
_CONDITIONS = {
    "clear": (0.0, 0.0, None),
    "partly_cloudy": (0.35, 0.0, None),
    "cloudy": (0.7, 0.0, None),
    "overcast": (1.0, 0.0, None),
    "fog": (0.8, 0.0, 300.0),
    "drizzle": (0.9, 0.8, None),
    "rain": (1.0, 4.0, None),
    "heavy_rain": (1.2, 15.0, None),
    "snow": (1.0, 0.0, None),
}
_DEFAULT_NORTH = math.pi / 2


def _parse_time(v):
    """local_time "HH:MM[:SS]" or seconds -> seconds since midnight, or None."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v) % 86400
    try:
        parts = [int(x) for x in str(v).split(":")]
        while len(parts) < 3:
            parts.append(0)
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    except ValueError:
        return None


def _parse_date(v):
    try:
        return _date.fromisoformat(str(v)[:10])
    except (TypeError, ValueError):
        return None


def tod_from_seconds(sec: float) -> float:
    """BeamNG: 0 = noon, 0.25 = dusk (18:00), 0.5 = midnight, 0.75 = dawn."""
    return (((sec / 3600.0) - 12.0) / 24.0) % 1.0


def utc_offset(tz_name, d, sec):
    """UTC offset in hours (number, DST included) for an IANA zone at that local date/time, or None when
    tzdata/zone is unavailable. BeamNG's celestial.lua does arithmetic on it, so it must not be a string."""
    if not tz_name:
        return None
    try:
        from zoneinfo import ZoneInfo
        dt = datetime.combine(d or _date(2000, 6, 21), _time(int(sec // 3600) % 24, int(sec % 3600 // 60)),
                              tzinfo=ZoneInfo(tz_name))
        off = dt.utcoffset()
    except Exception:
        return None
    if off is None:
        return None
    hours = off.total_seconds() / 3600.0
    return int(hours) if hours == int(hours) else hours


def _srgb(c):
    c = min(max(float(c), 0.0), 1.0)
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def fog_density_from_visibility(v):
    """Koschmieder: extinction = 3.912 / V. BeamNG's default 0.0001 corresponds to V ~ 39 km, used as the scale."""
    return 3.912 / float(v)


def _sea(ctx: Ctx):
    """A BeamNG sea at --sea-level, or at the level of the STJ's own sea body (water.bodies of kind sea / ocean),
    whose flat mesh is then left out. Lakes and rivers are not touched: a WaterPlane has no outline."""
    bodies = [b for b in ((getattr(ctx, "doc", None) or {}).get("water") or {}).get("bodies") or []
              if b.get("kind") in ("sea", "ocean") and isinstance(b.get("level"), (int, float))]
    z = getattr(getattr(ctx, "opts", None), "sea_level", None)
    source = "chosen by the user (--sea-level)"
    if z is None:
        if not bodies:
            return
        z, source = float(bodies[0]["level"]), "the level of the STJ's sea body"
    ocean = sea.load_ocean(ctx.opts.beamng_path)
    if ocean is None:
        ctx.report.drop("sea", "no WaterPlane readable from the game (--beamng-path)")
        return
    ctx.level.add(G_ENV, sea.sea_plane(ocean, z))
    ctx.sea_prims = [str((b.get("mesh") or {}).get("prim")) for b in bodies if (b.get("mesh") or {}).get("prim")]
    ctx.report.approx("sea", f"BeamNG WaterPlane at z {z:g} m, {source}; it has no outline and covers everything "
                      "lower; look copied from the install's own ocean")


def build(ctx: Ctx):
    rep = ctx.report
    _sea(ctx)
    e = ctx.doc.get("environment")
    if not isinstance(e, dict) or not e:
        ctx.level.add(G_LEVEL, env.level_info())
        ctx.level.add(G_ENV, env.time_of_day())
        ctx.level.add(G_ENV, env.scatter_sky())
        rep.approx("environment", "STJ has no environment; default BeamNG sky and time used")
        return

    sky = e.get("sky") or {}
    weather = e.get("default_weather") or {}
    geo = e.get("geo_reference") or {}
    lighting = e.get("lighting") or {}

    # --- time and place ---------------------------------------------------------------------------
    dt = e.get("default_time") or {}
    d = _parse_date(dt.get("date"))
    sec = _parse_time(dt.get("local_time"))
    tod_kw = {}
    # DR2 (Dirt2 converter): no sun in the standard fields, only its own presets in environment.x_dr2.lighting. Use the
    # dry midday one: its sun height gives the time of day, its sun colour the sun, its fog colour the fog.
    dr2 = ((e.get("x_dr2") or {}).get("lighting") or {}).get("midday_dry")
    if isinstance(dr2, dict) and sec is None and dr2.get("heightangle") is not None:
        lat0 = geo.get("latitude")
        phi = math.radians(float(lat0) if lat0 is not None else 50.0)
        sin_e = math.sin(math.radians(float(dr2["heightangle"])))
        # equinox (declination 0): sin(elevation) = cos(lat) * cos(hour angle)
        ha = math.acos(min(max(sin_e / max(math.cos(phi), 1e-3), -1.0), 1.0))
        sec = (12.0 + math.degrees(ha) / 15.0) * 3600.0
        if d is None:
            d = _date(2023, 3, 21)
        rep.approx("sun (x_dr2.lighting.midday_dry)", f"DR2 sun height {dr2['heightangle']:g} deg -> local solar time "
                   f"{int(sec // 3600):02d}:{int(sec % 3600 // 60):02d} on 21 March at latitude {math.degrees(phi):.1f}; "
                   "the DR2 sun azimuth is not matched (BeamNG derives it from the time and place)")
    if sec is not None:
        tod_kw["time"] = tod_from_seconds(sec)
        hh = f"{int(sec // 3600):02d}:{int(sec % 3600 // 60):02d}"
        rep.map("time of day", f"local {hh} -> TimeOfDay {tod_kw['time']:.4f} (0 = noon)")
        rep.bake("default_time", f"{d.isoformat() if d else 'no date'} {hh} local")
    else:
        rep.approx("time of day", "STJ has no default_time.local_time; BeamNG default time used")
    if d:
        tod_kw["date"] = (d.year, d.month, d.day)
    lat, lon = geo.get("latitude"), geo.get("longitude")
    if lat is not None and lon is not None:
        tod_kw["latitude"], tod_kw["longitude"] = float(lat), float(lon)
        rep.map("sun position", f"latitude {lat:.4f}, longitude {lon:.4f}" + (f", {d}" if d else ""))
    elif sec is not None:
        rep.approx("sun position", "no geo_reference latitude/longitude; BeamNG default location used")
    tz = e.get("timezone")
    if tz and sec is not None:
        off = utc_offset(tz, d, sec)
        if off:
            tod_kw["utc_offset"] = off
        else:
            rep.approx("timezone", f"{tz!r} could not be resolved (tzdata missing?); utcOffset left to BeamNG default")
    elif sec is not None:
        rep.approx("timezone", "no IANA timezone; utcOffset left to BeamNG default, sun time may be shifted")
    nh = e.get("north_heading")
    if nh is not None:
        diff = abs((float(nh) - _DEFAULT_NORTH + math.pi) % (2 * math.pi) - math.pi)
        if diff > math.radians(2.0):
            rep.approx("north_heading", f"STJ north is {math.degrees(float(nh)):.1f} deg (+Y = north is 90); BeamNG "
                       f"assumes +Y = north, so the sun is {math.degrees(diff):.0f} deg off. World not rotated")
    elif sec is not None and lat is not None:
        rep.approx("north_heading", "absent; +Y assumed to be north")
    ctx.level.add(G_ENV, env.time_of_day(**tod_kw))

    # --- weather resolution -----------------------------------------------------------------------
    cond = weather.get("condition")
    c_cover, c_precip, c_vis = _CONDITIONS.get(cond, (None, 0.0, None))
    if cond:
        rep.bake("weather.condition", repr(cond))

    # --- ScatterSky -------------------------------------------------------------------------------
    mie = 0.0004
    turb = sky.get("turbidity")
    if turb is not None:
        mie = round(min(max(0.0004 * float(turb) / 2.5, 0.0001), 0.004), 5)
        rep.approx("sky.turbidity", f"{turb} -> ScatterSky mieScattering {mie} (linear guess around BeamNG "
                   "vanilla levels' 0.0004 at turbidity 2.5)")
    model = sky.get("model")
    if model and model != "engine_default":
        rep.approx("sky.model", f"{model!r} drawn with BeamNG's own ScatterSky")
    if sky.get("hdri"):
        rep.drop("sky.hdri", "BeamNG skies are procedural ScatterSky; HDRI not used")
    sun = lighting.get("sun") or {}
    if "illuminance" in sun:
        rep.drop("lighting.sun.illuminance", "ScatterSky derives sun strength from time and skyBrightness")
    if "color_temperature" in sun:
        rep.drop("lighting.sun.color_temperature", "ScatterSky derives sun colour from sun elevation")
    sun_scale = None
    if isinstance(dr2, dict) and dr2.get("sunColour"):
        sun_scale = tuple(float(c) for c in dr2["sunColour"][:3]) + (1.0,)
        rep.approx("sun colour (x_dr2.lighting.midday_dry)", f"sunColour {dr2['sunColour']} -> ScatterSky sunScale")
    ctx.level.add(G_ENV, env.scatter_sky(mie, sun_scale))

    # --- LevelInfo fog ----------------------------------------------------------------------------
    fog = sky.get("fog") or {}
    vis = fog.get("visibility", weather.get("visibility", c_vis))
    li_kw = {}
    if vis:
        li_kw["fog_density"] = round(fog_density_from_visibility(vis), 6)
        li_kw["visible_distance"] = round(min(max(float(vis) * 1.5, 300.0), 4000.0), 1)
        rep.approx("visibility", f"{vis:g} m -> fogDensity {li_kw['fog_density']} (Koschmieder 3.912/V; BeamNG fog "
                   f"units unverified), visibleDistance {li_kw['visible_distance']:g} m")
    vd = float(getattr(getattr(ctx, "opts", None), "visible_distance", 0.0) or 0.0)
    if vd > 0:
        li_kw["visible_distance"] = vd
        rep.approx("visibleDistance", f"{vd:g} m (--visible-distance)")
    if fog.get("color"):
        li_kw["fog_color"] = tuple(round(_srgb(c), 4) for c in fog["color"][:3]) + (1.0,)
        rep.approx("sky.fog.color", "linear RGB converted to sRGB for fogColor")
    if not fog.get("color") and isinstance(dr2, dict) and dr2.get("fogColour"):
        li_kw["fog_color"] = tuple(round(_srgb(c), 4) for c in dr2["fogColour"][:3]) + (1.0,)
        rep.approx("fog colour (x_dr2.lighting.midday_dry)", f"fogColour {dr2['fogColour']} -> LevelInfo fogColor")
    if fog.get("height_falloff"):
        rep.drop("sky.fog.height_falloff", "LevelInfo fogAtmosphereHeight left at default; mapping unverified")
    ctx.level.add(G_LEVEL, env.level_info(**li_kw))

    # --- clouds -----------------------------------------------------------------------------------
    wind = weather.get("wind_speed")
    cl = sky.get("clouds") or {}
    cover = cl.get("coverage")
    if cover is None:
        cover, src = c_cover, f"condition {cond!r}"
    else:
        src = "sky.clouds.coverage"
    if cover:
        ctx.level.add(G_ENV, env.cloud_layer(round(float(cover), 3), wind_speed=round(0.1 + 0.01 * (wind or 0), 3)))
        rep.approx("clouds", f"{src} -> CloudLayer coverage {float(cover):.2f} (BeamNG scale not calibrated)")
    if cl.get("kind") and cl["kind"] != "none":
        rep.drop("sky.clouds.kind", "one generic cloud texture is used")

    # --- precipitation ----------------------------------------------------------------------------
    precip = weather.get("precipitation")
    if precip is None:
        precip = c_precip
    if cond == "snow":
        rep.drop("snow precipitation", "no reliable snow Precipitation datablock in BeamNG; level stays snow-free")
    elif precip and precip > 0:
        n = min(4000, round(300 + 250 * float(precip)))
        block = "rain_drop" if precip < 2.5 else "rain_medium"
        ctx.level.add(G_ENV, env.precipitation(n, block))
        rep.approx("precipitation", f"{precip:g} mm/h -> {block}, numDrops {n} (BeamNG has no rate unit; heuristic)")
        rep.bake("weather.precipitation", f"{precip:g} mm/h")

    # --- wind -------------------------------------------------------------------------------------
    if wind:
        strength = round(min(float(wind) / 20.0, 1.0), 3)
        ctx.level.add(G_ENV, env.forest_wind_emitter(strength))
        rep.approx("wind_speed", f"{wind:g} m/s -> ForestWindEmitter strength {strength} (speed/20, uncalibrated)")
        if weather.get("wind_from_heading") is not None:
            rep.drop("wind_from_heading", "ForestWindEmitter direction is not set by the converter")

    # --- things with no BeamNG equivalent -----------------------------------------------------------
    for k in ("air_temperature", "track_temperature", "relative_humidity"):
        if weather.get(k) is not None:
            rep.drop(f"weather.{k}", "no BeamNG environment field")
    if (weather.get("water_depth") or 0) > 0:
        rep.drop("weather.water_depth", f"{weather['water_depth']} m water film is not an environment object "
                 "(wet surfaces are a material / ground model matter)")
    lights = lighting.get("lights") or []
    if lights:
        whens = sum(1 for lt in lights if isinstance(lt, dict) and lt.get("when"))
        rep.drop("lighting.lights", f"{len(lights)} point/spot lights not converted yet")
        if whens:
            rep.bake("lighting.lights[].when", f"not evaluated ({whens} conditions); the lights are dropped")
    if lighting.get("usd_lights"):
        rep.drop("lighting.usd_lights", "UsdLux lights in meshes not converted")
    for k in ("weather_schedule", "weather_options", "probes", "climate"):
        if e.get(k):
            rep.drop(k, "only the default state is converted (no weather runtime)")
    season = e.get("season") or {}
    if (season.get("snow_cover") or 0) > 0:
        rep.drop("season.snow_cover", f"{season['snow_cover']} snow cover not representable in the environment")
    if season.get("ground") == "frozen":
        rep.drop("season.ground", "frozen ground not converted by the environment")
    if season.get("leaf_fraction") is not None and season["leaf_fraction"] < 1:
        rep.drop("season.leaf_fraction", "foliage amount not converted by the environment")
