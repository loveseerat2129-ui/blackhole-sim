import taichi as ti
import numpy as np
import math

# ============================================================================
# INITIALIZATION AND DEVICE COMPATIBILITY
# ============================================================================
try:
    ti.init(arch=ti.gpu)
except Exception:
    ti.init(arch=ti.cpu)
    print("Running on CPU, expect lower FPS. Lower the particle count if it crawls.")

# Dynamically adjust particle count based on hardware backend
arch = ti.lang.impl.current_cfg().arch
if arch == ti.cpu:
    N = 25000
    print("Detected CPU: scaling down to 25,000 particles for performance.")
else:
    N = 80000
    print("Detected GPU: running with 80,000 particles.")

# ============================================================================
# PHYSICS AND SIMULATION CONSTANTS
# ============================================================================
# Scale parameters (using normalized units where G = 1, M = 1)
G = 1.0                 # Gravitational constant
M = 5.0                 # Black hole mass
rg = 5.0                # Schwarzschild radius (Event Horizon is at r = 5.0)
r_in = 15.0             # Inner edge of accretion disk (marginally stable orbit)
r_out = 90.0            # Outer edge of accretion disk
z_thick = 0.04          # Vertical thickness ratio of the disk
time_scale = 1.0        # Time flow multiplier

# Accretion and turbulence parameters
viscosity = 0.006       # Angular momentum drag coefficient (slowly drives gas inward)
turb_strength = 0.03    # Strength of Magnetorotational Instability (MRI) velocity kicks
dt_base = 0.015         # Base simulation time step

# Jet parameters
jet_prob = 0.12         # Probability of crossing particles being redirected into the jet
jet_speed = 3.2         # Base velocity of jet particles shooting out of the horizon
jet_max_z = 37.5         # Height at which jet particles dissolve and respawn in disk
jet_spread = 0.05       # Relativistic jet divergence angle

# Thermodynamics (color temperature)
heating_rate = 8.5      # Conversion efficiency of potential energy/friction into heat
cooling_rate = 0.18     # Radiative cooling factor
ambient_temp = 0.15     # Ambient temperature of the interstellar gas

# Interaction parameters
mouse_grav = 7.0        # Strength of mouse gravitational pull
mouse_radius = 20.0      # Radius of mouse attraction influence
einstein_radius = 1.0   # Extreme gravitational lensing spacetime distortion

# ============================================================================
# TAICHI FIELDS
# ============================================================================
# 3D Physical state of simulation particles
pos = ti.Vector.field(3, dtype=ti.f32, shape=N)
vel = ti.Vector.field(3, dtype=ti.f32, shape=N)
temp = ti.field(dtype=ti.f32, shape=N)
state = ti.field(dtype=ti.i32, shape=N)    # 0 = Disk gas, 1 = Polar Jet gas
age = ti.field(dtype=ti.f32, shape=N)

# 2D Screen projection state for rendering
# We allocate 2*N slots to render both Primary and Secondary lensed images
max_render_particles = 2 * N
back_pos = ti.Vector.field(2, dtype=ti.f32, shape=max_render_particles)
back_color = ti.Vector.field(4, dtype=ti.f32, shape=max_render_particles)

front_pos = ti.Vector.field(2, dtype=ti.f32, shape=max_render_particles)
front_color = ti.Vector.field(4, dtype=ti.f32, shape=max_render_particles)

# Shadow indicator position (centered on screen)
bh_pos = ti.Vector.field(2, dtype=ti.f32, shape=1)

# Atomic render counters
back_count = ti.field(dtype=ti.i32, shape=())
front_count = ti.field(dtype=ti.i32, shape=())
spawn_ptr = ti.field(dtype=ti.i32, shape=())

# ============================================================================
# PROCEDURAL HELPER FUNCTIONS
# ============================================================================
@ti.func
def get_color_from_temp(t):
    """Maps temperature to a realistic blackbody-like thermal radiation color palette."""
    r, g, b = 0.0, 0.0, 0.0
    if t < 1.0:
        # Dull dark red/purple (cooler outer disk)
        r = t
        g = 0.05 * t
        b = 0.02 * t
    elif t < 2.0:
        # Deep orange
        r = 1.0
        g = 0.3 * (t - 1.0) + 0.05
        b = 0.05 * (t - 1.0) + 0.02
    elif t < 3.0:
        # Glowing gold
        r = 1.0
        g = 0.5 * (t - 2.0) + 0.35
        b = 0.2 * (t - 2.0) + 0.07
    elif t < 4.0:
        # Radiant white
        r = 1.0
        g = 0.15 * (t - 3.0) + 0.85
        b = 0.65 * (t - 3.0) + 0.27
    else:
        # Luminous electric blue (extremely hot inner boundary)
        r = 1.0 - 0.2 * (t - 4.0)
        g = 1.0 - 0.1 * (t - 4.0)
        b = 1.0
    return ti.Vector([ti.math.clamp(r, 0.0, 1.0), ti.math.clamp(g, 0.0, 1.0), ti.math.clamp(b, 0.0, 1.0)])

@ti.func
def respawn_particle(i):
    """Respawns a particle at a random outer orbit with Keplerian velocity."""
    u = ti.random()
    # Sample radius with concentration towards the center
    r = 6.0 + 6.0 * u * u
    theta = ti.random() * 2.0 * math.pi
    
    pos[i] = ti.Vector([
        r * ti.cos(theta),
        r * ti.sin(theta),
        (ti.random() - 0.5) * z_thick * r
    ])
    
    # Keplerian speed: v_K = sqrt( G*M*r ) / (r - r_g)
    v_K = ti.sqrt(r) / (r - rg + 1e-3)
    
    # Azimuthal orbit velocity + tiny thermal perturbation
    vel[i] = ti.Vector([
        -v_K * ti.sin(theta) + (ti.random() - 0.5) * 0.04 * v_K,
        v_K * ti.cos(theta) + (ti.random() - 0.5) * 0.04 * v_K,
        (ti.random() - 0.5) * 0.02 * v_K
    ])
    
    temp[i] = ambient_temp
    state[i] = 0
    age[i] = ti.random() * 5.0

# ============================================================================
# TAICHI KERNELS (GPU SIMULATION RUNTIME)
# ============================================================================
@ti.kernel
def initialize_particles():
    """Initializes the accretion disk structure and central black hole position."""
    bh_pos[0] = ti.Vector([0.5, 0.5])
    for i in range(N):
        # Dense concentration in the middle
        u = ti.random()
        r = r_in + (r_out - r_in) * u * u
        theta = ti.random() * 2.0 * math.pi
        
        pos[i] = ti.Vector([
            r * ti.cos(theta),
            r * ti.sin(theta),
            (ti.random() - 0.5) * z_thick * r
        ])
        
        v_K = ti.sqrt(r) / (r - rg + 1e-3)
        vel[i] = ti.Vector([
            -v_K * ti.sin(theta) + (ti.random() - 0.5) * 0.03 * v_K,
            v_K * ti.cos(theta) + (ti.random() - 0.5) * 0.03 * v_K,
            (ti.random() - 0.5) * 0.01 * v_K
        ])
        
        temp[i] = ti.pow(rg / (r - 0.96 * rg + 1e-3), 0.75) * 3.5
        state[i] = 0
        age[i] = ti.random() * 10.0

@ti.kernel
def spawn_particles_at_mouse(mouse_x: ti.f32, mouse_y: ti.f32, mouse_z: ti.f32, count: ti.i32):
    """Spawns new orbiting streams of gas at the user's cursor position."""
    for step in range(count):
        idx = ti.atomic_add(spawn_ptr[None], 1) % N
        
        theta = ti.random() * 2.0 * math.pi
        r_spread = ti.random() * 0.35
        
        px = mouse_x + r_spread * ti.cos(theta)
        py = mouse_y + r_spread * ti.sin(theta)
        pz = mouse_z + (ti.random() - 0.5) * 0.04
        
        pos[idx] = ti.Vector([px, py, pz])
        
        r = ti.sqrt(px*px + py*py + pz*pz + 1e-3)
        v_K = ti.sqrt(r) / (r - rg + 1e-3)
        
        # Spawn with matching Keplerian velocity direction + turbulence
        vel[idx] = ti.Vector([
            -v_K * (py / r) + (ti.random() - 0.5) * 0.06 * v_K,
            v_K * (px / r) + (ti.random() - 0.5) * 0.06 * v_K,
            (ti.random() - 0.02) * 0.02 * v_K
        ])
        
        temp[idx] = 1.2
        state[idx] = 0
        age[idx] = 0.0

@ti.kernel
def update_physics(dt: ti.f32, mouse_active: ti.i32, mx: ti.f32, my: ti.f32, mz: ti.f32, mass_mult: ti.f32, spin: ti.f32, naked: ti.i32):
    """Performs the semi-implicit Euler integration, accretion updates, and jet logic."""
    mouse_pos = ti.Vector([mx, my, mz])
    M_eff = M * mass_mult
    
    for i in range(N):
        p = pos[i]
        r_c_test = ti.sqrt(p.x*p.x + p.y*p.y + p.z*p.z + 1e-3)
        
        # Time Dilation (Niagara falls hovering)
        dt_local = dt
        if naked == 0:
            if r_c_test > rg:
                dt_local = dt * ti.max(0.01, ti.sqrt(1.0 - rg / r_c_test))
            else:
                dt_local = dt * 0.001
                
        age[i] += dt_local
        
        if state[i] == 1:
            # POLAR JET DYNAMICS (MHD Acceleration + Helical confinement)
            p = pos[i]
            v = vel[i]
            
            r = ti.sqrt(p.x*p.x + p.y*p.y + p.z*p.z + 1e-3)
            r_c = ti.max(r, 1.01 * rg)
            
            # 1. Gravitational pull
            a_grav = - (G * M) / ((r_c - rg) * (r_c - rg)) * (p / r_c)
            
            # 2. Magnetic helical fields
            # Radial confinement back to the spin axis
            a_conf = - 3.2 * ti.Vector([p.x, p.y, 0.0])
            # Azimuthal twist (helical spin)
            a_spin = 4.0 * ti.Vector([-v.y, v.x, 0.0])
            
            # 3. Radiation pressure / jet drive outward along z
            sign_z = 1.0 if p.z >= 0.0 else -1.0
            a_drive = 2.8 * sign_z * ti.Vector([0.0, 0.0, 1.0])
            
            a_total = a_grav + a_conf + a_spin + a_drive
            
            vel[i] += a_total * dt_local
            pos[i] += vel[i] * dt_local
            
            # Fade and dissolve at jet boundaries
            if ti.abs(pos[i].z) > jet_max_z:
                respawn_particle(i)
                
        elif state[i] == 2:
            # HAWKING RADIATION (Virtual Particles)
            # High speed escape
            pos[i] += vel[i] * dt_local
            temp[i] -= 2.0 * dt_local
            if temp[i] <= 0.0 or ti.sqrt(pos[i].x**2 + pos[i].y**2 + pos[i].z**2) > 15.0:
                respawn_particle(i)
                
        else:
            # ACCRETION DISK DYNAMICS
            p = pos[i]
            v = vel[i]
            
            r = ti.sqrt(p.x*p.x + p.y*p.y + p.z*p.z + 1e-3)
            
            if naked == 0 and r < 1.015 * rg:
                # Plunge / accretion horizon cross
                if ti.random() < jet_prob:
                    # Redirect to magnetic polar jet launch pad
                    state[i] = 1
                    z_sign = 1.0 if ti.random() > 0.5 else -1.0
                    pos[i] = ti.Vector([0.0, 0.0, 0.04 * z_sign])
                    
                    ang = ti.random() * 2.0 * math.pi
                    vel[i] = ti.Vector([
                        0.15 * ti.cos(ang),
                        0.15 * ti.sin(ang),
                        jet_speed * z_sign
                    ])
                    temp[i] = 5.0 # Super heated jet ignition
                else:
                    # Hawking radiation mechanism
                    hawking_prob = 0.03 / (mass_mult + 1e-3)
                    if ti.random() < hawking_prob:
                        state[i] = 2
                        pos[i] = (p / r) * (1.02 * rg)
                        vel[i] = (p / r) * 6.0
                        temp[i] = 10.0 / (mass_mult + 1e-3)
                    else:
                        respawn_particle(i)
            elif naked == 1 and r < 0.1 * rg:
                # Plunge into naked singularity
                respawn_particle(i)
            else:
                # 1. Paczynski-Wiita Relativistic Gravity Approximation
                a_grav = - (G * M_eff) / ((r - rg) * (r - rg)) * (p / r)
                
                # 1.b Frame Dragging (Kerr-Newman Lense-Thirring effect)
                a_frame = ti.Vector([-p.y, p.x, 0.0]) * (spin * 3.0 / (r * r * r + 1e-3))
                
                # 2. Viscous shear drag (angular momentum dissipation)
                a_drag = - viscosity * v
                
                # 3. Magnetic turbulence kicks (MRI)
                kick = ti.Vector([ti.random() - 0.5, ti.random() - 0.5, ti.random() - 0.5]) * 2.0
                a_turb = kick * turb_strength
                
                # 4. User cursor gravitational pull
                a_mouse = ti.Vector([0.0, 0.0, 0.0])
                if mouse_active == 1:
                    d_m = mouse_pos - p
                    d_m_dist = ti.sqrt(d_m.x*d_m.x + d_m.y*d_m.y + d_m.z*d_m.z + 1e-3)
                    if d_m_dist < mouse_radius:
                        a_mouse = mouse_grav * (d_m / (d_m_dist * d_m_dist + 0.1))
                
                a_total = a_grav + a_frame + a_drag + a_turb + a_mouse
                
                # Integration with local time dilation
                vel[i] += a_total * dt_local
                pos[i] += vel[i] * dt_local
                
                # Quantum Jitter (uncertainty near the black hole)
                momentum = vel[i].norm() + 1e-3
                wavelength = 0.015 / momentum
                pos[i] += ti.Vector([ti.random()-0.5, ti.random()-0.5, ti.random()-0.5]) * wavelength * dt_local
                
                # Heat profile updates
                dE_pot = -ti.math.dot(v, a_grav)
                heating = heating_rate * ti.max(0.0, dE_pot) + 0.12 * viscosity * ti.math.dot(v, v)
                cooling = cooling_rate * (temp[i] - ambient_temp)
                
                temp[i] += (heating - cooling) * dt_local
                temp[i] = ti.max(temp[i], 0.0)

@ti.kernel
def clear_render_buffers():
    """Resets projected coordinates out of screen boundaries to ensure clean drawing."""
    for i in range(max_render_particles):
        back_pos[i] = ti.Vector([-15.0, -15.0])
        front_pos[i] = ti.Vector([-15.0, -15.0])
        back_color[i] = ti.Vector([0.0, 0.0, 0.0, 0.0])
        front_color[i] = ti.Vector([0.0, 0.0, 0.0, 0.0])

@ti.kernel
def project_and_lens(
    cam_pos_x: ti.f32, cam_pos_y: ti.f32, cam_pos_z: ti.f32,
    cam_fwd_x: ti.f32, cam_fwd_y: ti.f32, cam_fwd_z: ti.f32,
    cam_rgt_x: ti.f32, cam_rgt_y: ti.f32, cam_rgt_z: ti.f32,
    cam_up_x: ti.f32,  cam_up_y: ti.f32,  cam_up_z: ti.f32,
    aspect: ti.f32,
    tan_half_fov: ti.f32,
    einstein_r: ti.f32,
    mass_mult: ti.f32,
    naked: ti.i32
):
    """Projects 3D particle positions to 2D using Schwarzschild lens deflection equations."""
    back_count[None] = 0
    front_count[None] = 0
    
    cam_pos = ti.Vector([cam_pos_x, cam_pos_y, cam_pos_z])
    cam_fwd = ti.Vector([cam_fwd_x, cam_fwd_y, cam_fwd_z])
    cam_rgt = ti.Vector([cam_rgt_x, cam_rgt_y, cam_rgt_z])
    cam_up = ti.Vector([cam_up_x, cam_up_y, cam_up_z])
    
    for i in range(N):
        p = pos[i]
        
        # Remove particles in the center of the black hole
        r_p = ti.sqrt(p.x*p.x + p.y*p.y + p.z*p.z)
        if naked == 0 and r_p < 1.0 * rg:
            continue
            
        v = vel[i]
        t = temp[i]
        st = state[i]
        
        v_pc = p - cam_pos
        z_cam = ti.math.dot(v_pc, cam_fwd)
        
        # Clip particles behind camera view frustum
        if z_cam < 0.1:
            continue
            
        x_cam = ti.math.dot(v_pc, cam_rgt)
        y_cam = ti.math.dot(v_pc, cam_up)
        
        # Standard unlensed perspective projection
        u = x_cam / (z_cam * tan_half_fov * aspect)
        v_proj = y_cam / (z_cam * tan_half_fov)
        
        theta_ang = ti.sqrt(u*u + v_proj*v_proj + 1e-5)
        
        # Check if the particle is behind or in front of the black hole
        delta_z = ti.math.dot(p, cam_fwd)
        
        # Smoothly scale lensing strength to zero for particles in front of the hole
        w = 1.0
        if delta_z < 0.0:
            w = ti.max(0.0, 1.0 + delta_z / 12.0)
            
        theta_E_eff = w * einstein_r
        
        # Color based on particle speed
        speed = v.norm()
        speed_color_val = speed * 1.35
        
        # Make the region near the event horizon glow hotter
        if r_p < 2.5 * rg:
            speed_color_val += (2.5 * rg - r_p) * 2.5
            
        # Gravitational Redshift (time dilation dims the high frequencies)
        redshift_factor = ti.sqrt(ti.max(0.01, 1.0 - rg / r_p)) if naked == 0 else 1.0
        speed_color_val *= redshift_factor
            
        color_base = get_color_from_temp(speed_color_val)
        
        brightness = ti.math.clamp(speed_color_val / 1.8, 0.2, 1.6)
        color_base *= brightness
        alpha = ti.math.clamp(speed_color_val / 1.2, 0.18, 0.85)
        
        if st == 1:
            # Jet color fade at heights
            z_fade = ti.max(0.0, 1.0 - ti.abs(p.z) / jet_max_z)
            color_base *= (0.6 + 0.4 * z_fade)
            alpha *= z_fade
        elif st == 2:
            # Hawking Radiation Flash
            color_base = ti.Vector([0.8, 0.95, 1.0])
            brightness = ti.min(3.0, temp[i] / 5.0)
            color_base *= brightness
            alpha = ti.math.clamp(temp[i] / 8.0, 0.4, 1.0)
            
        # RELATIVISTIC BEAMING (Doppler boosting)
        # Compute velocity relative to observer
        cam_dir = cam_pos - p
        d_cam = cam_dir / ti.max(cam_dir.norm(), 1e-4)
        v_los = ti.math.dot(v, d_cam)
        
        # Doppler factor
        doppler = 1.0 + 0.38 * v_los
        doppler = ti.math.clamp(doppler, 0.15, 2.8)
        
        doppler_3 = doppler * doppler * doppler
        color_beamed = color_base * doppler_3
        
        # Frequency shift color blending
        if doppler > 1.0:
            # Blue-shift (hotter, whiter spectrum)
            mix_factor = (doppler - 1.0) * 0.45
            color_beamed = ti.math.mix(color_beamed, ti.Vector([0.8, 0.9, 1.0]) * doppler_3, mix_factor)
        else:
            # Red-shift (cooler, dimmer spectrum)
            color_beamed *= ti.Vector([1.0, 0.55, 0.35])
            
        color_final = ti.Vector([
            ti.math.clamp(color_beamed.x, 0.0, 1.0),
            ti.math.clamp(color_beamed.y, 0.0, 1.0),
            ti.math.clamp(color_beamed.z, 0.0, 1.0),
            alpha
        ])
        
        # GRAVITATIONAL LENS EQUATION (Schwarzschild approximation)
        # 1. Primary Image (Deflected outward)
        phi_1 = (theta_ang + ti.sqrt(theta_ang * theta_ang + 4.0 * theta_E_eff * theta_E_eff)) * 0.5
        u1 = (phi_1 / theta_ang) * u
        v1 = (phi_1 / theta_ang) * v_proj
        
        # Primary Image Magnification
        mu_1 = 0.25 * (theta_ang / ti.sqrt(theta_ang * theta_ang + 4.0 * theta_E_eff * theta_E_eff + 1e-4) + 
                       ti.sqrt(theta_ang * theta_ang + 4.0 * theta_E_eff * theta_E_eff) / (theta_ang + 1e-4) + 2.0)
        mu_1 = ti.min(mu_1, 3.5)
        
        screen_x1 = 0.5 * u1 + 0.5
        screen_y1 = 0.5 * v1 + 0.5
        
        color_final_1 = color_final
        color_final_1.w *= ti.sqrt(mu_1)
        
        # Depth sorting (Painter's algorithm boundary split)
        if delta_z < 0.0:
            idx = ti.atomic_add(front_count[None], 1)
            if idx < max_render_particles:
                front_pos[idx] = ti.Vector([screen_x1, screen_y1])
                front_color[idx] = color_final_1
        else:
            idx = ti.atomic_add(back_count[None], 1)
            if idx < max_render_particles:
                back_pos[idx] = ti.Vector([screen_x1, screen_y1])
                back_color[idx] = color_final_1
                
        # 2. Secondary Image (Inner Einstein sub-ring, visible for background rays)
        if theta_E_eff > 1e-2:
            phi_2 = (theta_ang - ti.sqrt(theta_ang * theta_ang + 4.0 * theta_E_eff * theta_E_eff)) * 0.5
            u2 = (phi_2 / theta_ang) * u
            v2 = (phi_2 / theta_ang) * v_proj
            
            # Secondary Image Magnification
            mu_2 = 0.25 * (theta_ang / ti.sqrt(theta_ang * theta_ang + 4.0 * theta_E_eff * theta_E_eff + 1e-4) + 
                           ti.sqrt(theta_ang * theta_ang + 4.0 * theta_E_eff * theta_E_eff) / (theta_ang + 1e-4) - 2.0)
            mu_2 = ti.min(mu_2, 3.5)
            
            screen_x2 = 0.5 * u2 + 0.5
            screen_y2 = 0.5 * v2 + 0.5
            
            color_final_2 = color_final
            color_final_2.w *= ti.sqrt(mu_2) * 0.7 # secondary ring is slightly fainter
            
            # Secondary image wraps behind and is always drawn behind the shadow
            idx = ti.atomic_add(back_count[None], 1)
            if idx < max_render_particles:
                back_pos[idx] = ti.Vector([screen_x2, screen_y2])
                back_color[idx] = color_final_2

# ============================================================================
# MAIN SIMULATION RUNTIME ENVIRONMENT
# ============================================================================
def main():
    # Setup windows and UI layout
    width = 1280
    height = 800
    aspect = width / height
    
    window = ti.ui.Window("Supermassive Black Hole Accretion Disk Sim", (width, height))
    canvas = window.get_canvas()
    
    # Initialize physics states
    initialize_particles()
    
    # Orbiting camera state
    angle = 1.35
    orbit_speed = 0.12
    cam_height = 12.0
    cam_dist = 35.0
    fov_deg = 45.0
    
    paused = False
    auto_orbit = True
    time_mult = 1.0
    
    # Advanced Physics toggles
    bh_mass_val = 1.0
    bh_spin_val = 0.85
    naked_mode = 0
    
    # Display startup instructions in the console
    print("\n" + "="*80)
    print("      CINEMATIC BLACK HOLE ACCRETION DISK SIMULATION (Antigravity Code)")
    print("="*80)
    print("  PHYSICS & EMERGENT PHENOMENA:")
    print("    * General Relativistic Approximation : Paczyński-Wiita Gravity Potential")
    print("    * Innermost Stable Circular Orbit   : Visible plunging threshold at r = 3.0")
    print("    * Relativistic Lensing (Einstein)   : Front/Back ray splitting and double imaging")
    print("    * Relativistic Doppler Beaming      : Velocity-based brightness asymmetry")
    print("    * Active Galactic Nuclei Jets       : Outward MHD helically constrained polar streams")
    print("    * Quantum Uncertainty           : Wavelength jitter inversely proportional to momentum")
    print("  CONTROLS:")
    print("    * [SPACE]       : Pause / Resume simulation flow")
    print("    * [R]           : Reset accretion disk structure")
    print("    * [C]           : Toggle automatic camera orbital rotation")
    print("    * [N]           : Toggle Naked Singularity Mode (strips Event Horizon)")
    print("    * [m/M]         : Decrease/Increase Black Hole Mass (changes Hawking Radiation rate)")
    print("    * [UP Arrow]    : Speed up time flow")
    print("    * [DOWN Arrow]  : Slow down time flow")
    print("    * [Left Mouse]  : Drag to gravitationally attract particles")
    print("    * [Right Mouse] : Drag to inject new orbiting gas streams at the cursor")
    print("="*80 + "\n")
    
    # Frame clock
    t_elapsed = 0.0
    
    while window.running:
        # Keyboard press checks
        if window.get_event(ti.ui.PRESS):
            event = window.event
            if event.key == ti.ui.ESCAPE:
                break
            elif event.key == ' ':
                paused = not paused
            elif event.key in ('r', 'R'):
                initialize_particles()
                back_count[None] = 0
                front_count[None] = 0
                spawn_ptr[None] = 0
                print("Accretion disk reset.")
            elif event.key in ('c', 'C'):
                auto_orbit = not auto_orbit
                print(f"Camera rotation toggled: {'ON' if auto_orbit else 'OFF'}")
            elif event.key == 'n' or event.key == 'N':
                naked_mode = 1 - naked_mode
                print(f"Naked Singularity Mode: {'ON' if naked_mode else 'OFF'}")
            elif event.key == 'm':
                bh_mass_val = max(0.1, bh_mass_val - 0.1)
                print(f"Black Hole Mass decreased to: {bh_mass_val:.1f}")
            elif event.key == 'M':
                bh_mass_val += 0.1
                print(f"Black Hole Mass increased to: {bh_mass_val:.1f}")
                
        # Time step scaling
        if window.is_pressed(ti.ui.UP):
            time_mult = min(time_mult + 0.04, 3.0)
        if window.is_pressed(ti.ui.DOWN):
            time_mult = max(time_mult - 0.04, 0.1)
            
        dt = dt_base * time_mult
        
        # Camera orbital positioning
        if not paused and auto_orbit:
            angle += orbit_speed * dt_base
            
        cam_pos = np.array([cam_dist * math.cos(angle), cam_dist * math.sin(angle), cam_height], dtype=np.float32)
        cam_target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        cam_up_init = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        
        # Calculate camera coordinate axes
        cam_fwd = cam_target - cam_pos
        cam_fwd /= np.linalg.norm(cam_fwd)
        
        cam_rgt = np.cross(cam_fwd, cam_up_init)
        cam_rgt /= np.linalg.norm(cam_rgt)
        
        cam_up = np.cross(cam_rgt, cam_fwd)
        cam_up /= np.linalg.norm(cam_up)
        
        # Interactive Mouse Ray intersection with z = 0 disk plane
        mx, my = window.get_cursor_pos()
        tan_fov = math.tan(math.radians(fov_deg) / 2.0)
        
        u_mouse = (2.0 * mx - 1.0) * tan_fov * aspect
        v_mouse = (2.0 * my - 1.0) * tan_fov
        
        d_cam = u_mouse * cam_rgt + v_mouse * cam_up + cam_fwd
        d_ray = d_cam / np.linalg.norm(d_cam)
        
        mouse_active = 0
        mouse_pos_3d = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        
        # Check mouse buttons
        is_lmb = window.is_pressed(ti.ui.LMB)
        is_rmb = window.is_pressed(ti.ui.RMB)
        
        if is_lmb or is_rmb:
            if abs(d_ray[2]) > 1e-4:
                t_intersect = -cam_pos[2] / d_ray[2]
                if t_intersect > 0:
                    mouse_pos_3d = cam_pos + t_intersect * d_ray
                    # Limit interaction region to prevent infinite stretching
                    if np.linalg.norm(mouse_pos_3d[:2]) < 20.0:
                        mouse_active = 1
                        
        # Active physics solver with sub-stepping for orbital stability
        if not paused:
            sub_steps = 5
            sub_dt = dt / sub_steps
            for _ in range(sub_steps):
                update_physics(sub_dt, mouse_active, mouse_pos_3d[0], mouse_pos_3d[1], mouse_pos_3d[2], bh_mass_val, bh_spin_val, naked_mode)
            if is_rmb and mouse_active:
                # Inject orbiting gas at mouse position
                spawn_particles_at_mouse(mouse_pos_3d[0], mouse_pos_3d[1], mouse_pos_3d[2], 120)
                
        # Clear projection buffer elements
        clear_render_buffers()
        
        # Calculate lensed projections
        project_and_lens(
            cam_pos[0], cam_pos[1], cam_pos[2],
            cam_fwd[0], cam_fwd[1], cam_fwd[2],
            cam_rgt[0], cam_rgt[1], cam_rgt[2],
            cam_up[0], cam_up[1], cam_up[2],
            aspect, tan_fov, einstein_radius,
            bh_mass_val, naked_mode
        )
        
        # Render scene layers (Painter's algorithm split)
        # Background: Deep navy blue
        canvas.set_background_color((0.015, 0.015, 0.055))
        
        # Particle size (scaled slightly by GPU/CPU density)
        particle_size = 0.003 if arch != ti.cpu else 0.0045
        
        # 1. Render all back lensed images (primary + secondary)
        if back_count[None] > 0:
            canvas.circles(back_pos, radius=particle_size, per_vertex_color=back_color)
            
        # 2. Render Black Hole central shadow
        # Shadow size: R_shadow = 2.6 rg, scaled into screen-space radius
        shadow_radius = 2.6 / (cam_dist * tan_fov * 2.0)
        
        if naked_mode == 0:
            # Intense photon ring formed by heating matter as it enters
            canvas.circles(bh_pos, radius=shadow_radius * 1.15, color=(0.5, 0.1, 0.0))
            canvas.circles(bh_pos, radius=shadow_radius * 1.08, color=(0.8, 0.4, 0.1))
            canvas.circles(bh_pos, radius=shadow_radius * 1.03, color=(1.0, 0.8, 0.5))
            
            # The Event Horizon (Pitch black, nothing escapes)
            canvas.circles(bh_pos, radius=shadow_radius, color=(0.0, 0.0, 0.0))
        else:
            # Naked Singularity exposed!
            canvas.circles(bh_pos, radius=shadow_radius * 0.3, color=(0.2, 0.2, 1.0))
            canvas.circles(bh_pos, radius=shadow_radius * 0.15, color=(0.8, 0.8, 1.0))
            canvas.circles(bh_pos, radius=shadow_radius * 0.05, color=(1.0, 1.0, 1.0))
        
        # 3. Render front unlensed images
        if front_count[None] > 0:
            canvas.circles(front_pos, radius=particle_size, per_vertex_color=front_color)
            
        window.show()

if __name__ == '__main__':
    main()
