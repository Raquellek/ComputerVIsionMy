import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation

# --- Define simplified lighting function ---
def apply_cel_shading(light_intensity):
    """Simplify the light intensity into distinct bands."""
    if light_intensity > 0.7:
        return 'lightyellow'  # Bright area
    elif light_intensity > 0.4:
        return 'yellow'  # Mid-tone
    else:
        return 'orange'  # Shadow area

# --- Function to create a scene with cel shading ---
def create_cel_shaded_scene(ax, x_center, y_center, radius, light_source):
    """Create a scene with a toon-shaded circle (representing an object)."""
    # Apply lighting based on the light source
    dist_to_light = np.sqrt((x_center - light_source[0])**2 + (y_center - light_source[1])**2)
    light_intensity = max(0, min(1, 1 - dist_to_light / 10))  # Light decreases with distance
    fill_color = apply_cel_shading(light_intensity)
    
    # Add a circle with the simplified cel shading
    circle = patches.Circle((x_center, y_center), radius, color=fill_color, lw=2, edgecolor='black')
    ax.add_patch(circle)
    
    # Add outline for cartoonish effect
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect('equal', adjustable='box')

# --- Animation Update Function ---
def update(frame):
    """Update the position of the light source and the scene for animation."""
    ax.clear()  # Clear previous frame
    
    # Move the light source around in a circular path
    light_source = (5 + 3 * np.cos(frame * 0.1), 5 + 3 * np.sin(frame * 0.1))
    
    # Create the scene with the moving light source
    create_cel_shaded_scene(ax, 5, 5, 2, light_source)
    
    # Title to show current frame
    ax.set_title(f"Cel Shading Simulation: Frame {frame+1}")
    
    return ax.patches

# --- Set up the plot for animation ---
fig, ax = plt.subplots()
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)

# Create animation
ani = FuncAnimation(fig, update, frames=100, interval=50, blit=False)

# Show the animation
plt.show()