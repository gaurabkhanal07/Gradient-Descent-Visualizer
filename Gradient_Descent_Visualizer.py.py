import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import numpy as np
import time
import colorsys


class GradientDescentVisualizer3D:
    def __init__(self):
        pygame.init()
        self.display = (1400, 800)
        pygame.display.set_mode(self.display, DOUBLEBUF | OPENGL)
        pygame.display.set_caption("3D Gradient Descent Visualization")

        self.init_opengl()                  
        self.setup_parameters()
        self.prepare_surfaces()
        self.run_gradient_descent()
        self.print_intro()

    def init_opengl(self):
        glEnable(GL_DEPTH_TEST)     #enable depth buffer process for the opaque
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)   #enable blending for transparency
        glEnable(GL_LINE_SMOOTH)                            #smooth the wireframes lines
        glHint(GL_LINE_SMOOTH_HINT, GL_NICEST)

        glMatrixMode(GL_PROJECTION)                          #Setup the camera projection for the visualization
        glLoadIdentity()
        gluPerspective(45, self.display[0] / self.display[1], 0.1, 50.0)
        glMatrixMode(GL_MODELVIEW)

    def setup_parameters(self):
        self.res = 50                       #sets the grid resolution of the plane
        self.lr = 0.1
        self.max_steps = 100
        self.animation_speed = 0.15
        self.step = 0
        self.paused = False

        self.path_orig = []                # Initializes storage for gradient descent paths
        self.path_cost = []
        self.start_pos = np.array([2.0, 1.5])
        self.last_update = time.time()

        self.dragging = False               #Sets initial rotation, zoom, and mouse state.
        self.last_mouse = (0, 0)
        self.rot_x = 20
        self.rot_y = 0
        self.zoom = 1.0  

        self.target_min = np.array([0.0, 0.0])  #set the minimum point
        self.show_wire = True

    def original_func(self, x, y):              #It is the function where there is local minimas as well as global minimas
        return np.sin(x) * np.cos(y) + 0.1 * (x ** 2 + y ** 2)

    def cost_func(self, x, y):                  #It is the convex function which has one global minima
        return 0.5 * (x ** 2 + y ** 2) + 0.1 * x * y + 0.02 * (x ** 4 + y ** 4)

    def grad_original(self, x, y):              # Computes gradient (partial derivatives) of original function.
        return np.array([np.cos(x) * np.cos(y) + 0.2 * x, -np.sin(x) * np.sin(y) + 0.2 * y])

    def grad_cost(self, x, y):                  #Computes gradient of cost function.
        return np.array([
            x + 0.1 * y + 0.08 * x ** 3,
            y + 0.1 * x + 0.08 * y ** 3
        ])

    def prepare_surfaces(self):                 #Creates 2D grids (X, Y) and computes corresponding Z values for both functions
        self.X, self.Y = np.meshgrid(np.linspace(-3, 3, self.res), np.linspace(-3, 3, self.res))
        self.Z_orig = self.original_func(self.X, self.Y)
        self.Z_cost = self.cost_func(self.X, self.Y)

    def run_gradient_descent(self):           #resets the old paths and run the gradient descent 
        self.path_orig.clear()
        self.path_cost.clear()
        self.step = 0

        p1 = self.start_pos.copy()             #runs the gradient descent for the original function
        for _ in range(self.max_steps):
            z = self.original_func(p1[0], p1[1])  #stores each step (x, y, z) and moves against the gradient.
            self.path_orig.append((p1[0], p1[1], z))
            grad = self.grad_original(p1[0], p1[1])
            p1 -= self.lr * grad
            if np.linalg.norm(grad) < 1e-3:         # Stops if gradient is small (close to minimum).
                break

        p2 = self.start_pos.copy()              #runs the gradient descent for the cost function
        for _ in range(self.max_steps):
            z = self.cost_func(p2[0], p2[1])
            self.path_cost.append((p2[0], p2[1], z))
            grad = self.grad_cost(p2[0], p2[1])
            p2 -= self.lr * grad
            if np.linalg.norm(grad) < 1e-3:
                break

    def color_by_height(self, z, cost=False):           #Converts z-height to an RGB color using HSV(Hue saturation and value) scale.
        z_min, z_max = (0, 8) if cost else (-2, 4)
        norm = max(0, min(1, (z - z_min) / (z_max - z_min)))
        hue = (1 - norm) * (0.67 if cost else 0.8)
        rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
        return rgb

    def draw_surface(self, X, Y, Z, offset=0, cost=False):  #Draws the filled 3D surface using OpenGL quads.
        glPushMatrix()
        glTranslatef(offset, 0, 0)
        glBegin(GL_QUADS)
        for i in range(self.res - 1):
            for j in range(self.res - 1):
                for dx, dy in [(0, 0), (1, 0), (1, 1), (0, 1)]:
                    x, y = X[i + dx][j + dy], Y[i + dx][j + dy]
                    z = Z[i + dx][j + dy]
                    glColor3f(*self.color_by_height(z, cost))
                    glVertex3f(x, y, z)
        glEnd()
        glPopMatrix()

    def draw_wire(self, X, Y, Z, offset=0):         #draw the wireframe
        glPushMatrix()
        glTranslatef(offset, 0, 0)
        glColor4f(0.2, 0.2, 0.2, 0.4)
        glLineWidth(1)
        for grid in (X, Y):
            for i in range(self.res):
                glBegin(GL_LINE_STRIP)
                for j in range(self.res):
                    glVertex3f(X[i][j], Y[i][j], Z[i][j])
                glEnd()
        glPopMatrix()

    def draw_path(self, path, offset=0, color=(1.0, 0.2, 0.2)):     #Draws the path taken by gradient descent as a line and dots.
        glPushMatrix()
        glTranslatef(offset, 0, 0)
        glColor3f(*color)
        glLineWidth(4)
        glBegin(GL_LINE_STRIP)
        for i in range(min(self.step + 1, len(path))):
            x, y, z = path[i]
            glVertex3f(x, y, z + 0.1)
        glEnd()

        glPointSize(6)
        glBegin(GL_POINTS)
        for i in range(min(self.step + 1, len(path))):
            x, y, z = path[i]
            alpha = 0.3 + 0.7 * (i / max(1, self.step))
            glColor4f(*color, alpha)
            glVertex3f(x, y, z + 0.1)
        glEnd()
        glPopMatrix()

    def draw_current(self, path, offset=0, color=(1.0, 0.0, 0.0)):
        if self.step < len(path):
            x, y, z = path[self.step]
            glPushMatrix()
            glTranslatef(offset, 0, 0)
            for size, alpha in [(12, 1.0), (20, 0.5)]:
                glColor4f(*color, alpha)
                glPointSize(size)
                glBegin(GL_POINTS)
                glVertex3f(x, y, z + 0.2)
                glEnd()
            glPopMatrix()

    def draw_target(self, offset=0):
        x, y = self.target_min
        z = self.cost_func(x, y)
        glPushMatrix()
        glTranslatef(offset, 0, 0)
        for size, alpha in [(15, 1.0), (30, 0.3)]:
            glColor4f(1.0, 0.0, 0.0, alpha)
            glPointSize(size)
            glBegin(GL_POINTS)
            glVertex3f(x, y, z + 0.3)
            glEnd()
        glPopMatrix()

    def update(self):
        now = time.time()
        # Since paused is unused, animation runs always
        if now - self.last_update > self.animation_speed:
            if self.step < min(len(self.path_orig), len(self.path_cost)) - 1:
                self.step += 1
                self.last_update = now

    def handle_input(self):
        for event in pygame.event.get():
            if event.type == QUIT or (event.type == KEYDOWN and event.key == K_ESCAPE):
                return False
            elif event.type == KEYDOWN:
                if event.key == K_r:
                    self.run_gradient_descent()
                elif event.key == K_c:
                    self.start_pos = np.random.uniform(-2, 2, 2)
                    self.run_gradient_descent()
                elif event.key in (K_PLUS, K_EQUALS):
                    self.lr = min(0.5, self.lr + 0.02)
                    self.run_gradient_descent()
                elif event.key == K_MINUS:
                    self.lr = max(0.01, self.lr - 0.02)
                    self.run_gradient_descent()
            elif event.type == MOUSEBUTTONDOWN:
                # Ignore wheel events now (4 and 5)
                if event.button not in (4, 5):
                    self.dragging = True
                    self.last_mouse = pygame.mouse.get_pos()
            elif event.type == MOUSEBUTTONUP:
                self.dragging = False
            elif event.type == MOUSEMOTION and self.dragging:
                mx, my = pygame.mouse.get_pos()
                dx, dy = mx - self.last_mouse[0], my - self.last_mouse[1]
                self.rot_y += dx * 0.3
                self.rot_x = max(-90, min(90, self.rot_x + dy * 0.3))
                self.last_mouse = (mx, my)
        return True

    def render(self):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        glTranslatef(0.0, 0.0, -15 / self.zoom)
        glRotatef(self.rot_x, 1, 0, 0)
        glRotatef(self.rot_y, 0, 0, 1)

        self.draw_surface(self.X, self.Y, self.Z_orig, offset=-4, cost=False)
        if self.show_wire:
            self.draw_wire(self.X, self.Y, self.Z_orig, offset=-4)
        self.draw_path(self.path_orig, offset=-4, color=(1.0, 0.2, 0.2))
        self.draw_current(self.path_orig, offset=-4)

        self.draw_surface(self.X, self.Y, self.Z_cost, offset=4, cost=True)
        if self.show_wire:
            self.draw_wire(self.X, self.Y, self.Z_cost, offset=4)
        self.draw_path(self.path_cost, offset=4, color=(1.0, 0.0, 0.0))
        self.draw_current(self.path_cost, offset=4, color=(1.0, 0.0, 0.0))
        self.draw_target(offset=4)

        pygame.display.flip()

    def print_intro(self):
        print("3D Convex Gradient Descent Visualizer\n")
        print("Controls:")
        print("  Mouse drag     - Rotate")
        print("  R              - Restart")
        print("  C              - New Start Position")
        print("  +/-            - Adjust Learning Rate")
        print("  ESC            - Exit\n")

    def run(self):
        clock = pygame.time.Clock()
        while self.handle_input():
            self.update()
            self.render()
            clock.tick(60)
        pygame.quit()


if __name__ == "__main__":
    GradientDescentVisualizer3D().run()
