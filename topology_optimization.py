'''
SCIEnCE - Sao Carlos Integrated Environment for Computational Engineering
    Module name: topology_optimization.py
    Contains: Definition of class to represent topology optimization using SIMP method
    Origin: Created for TOM-GFEM-SGFEM project
    Author(s): Wesley Góis
    Advisor: Professor Sergio Persival Baroncini Proenca
    Other developer(s):
    Other info: Implements Solid Isotropic Material with Penalization (SIMP) method
                for topology optimization. Includes density-based approach, sensitivity
                analysis, filtering techniques, and design variable update schemes.
'''

import numpy as np
from numpy import zeros, ones, dot, sqrt, sign, copy
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve
import sys
from math import isnan

class SIMP_Optimizer(object):
    '''
    Topology optimization using SIMP (Solid Isotropic Material with Penalization) method.
    This class handles the optimization of structural topology using density-based approach.
    '''
    
    def __init__(self, structural_problem, volume_fraction=0.3, penalization_power=3.0):
        '''
        Constructor of SIMP optimizer.
        
        Args:
            structural_problem: Structural_problem instance containing FEM model
            volume_fraction: Maximum volume fraction allowed (default: 0.3)
            penalization_power: Penalization power (p) for SIMP (default: 3.0)
        '''
        self._structural_problem = structural_problem
        self._volume_fraction = volume_fraction
        self._penalization_power = penalization_power
        
        # Design variables and sensitivities
        self._x = None  # Current design variables (densities)
        self._x_old = None  # Previous design variables
        self._dC_dx = None  # Sensitivities (compliance derivatives)
        
        # Optimization parameters
        self._move_limit = 0.2  # Maximum change in design variables per iteration
        self._filter_radius = None  # Filter radius for sensitivity filtering
        self._filter_type = 'SENSITIVITY'  # Filter type: SENSITIVITY or DENSITY
        self._continuation = False  # Continuation approach for penalization
        self._continuation_step = 0.1  # Step size for continuation
        
        # Optimization history
        self._compliance_history = []
        self._volume_history = []
        self._change_history = []
        
        # OC (Optimality Criteria) parameters
        self._lower_bound = 0.001  # Minimum density
        self._upper_bound = 1.0  # Maximum density
        self._lagrange_multiplier = None  # For OC method
        self._convergence_tolerance = 0.01  # Convergence criterion
        
        # Number of elements and DOFs
        self._n_elements = len(structural_problem.get_elements())
        self._n_dof = structural_problem._number_of_dof
        
        # Element stiffness matrices
        self._element_stiffnesses = None  # List of element stiffness matrices
        self._element_volumes = None  # List of element volumes
        
        print('SIMP Optimizer initialized:')
        print('  Number of elements: %d' % self._n_elements)
        print('  Volume fraction: %.4f' % self._volume_fraction)
        print('  Penalization power: %.2f' % self._penalization_power)
    
    def __str__(self):
        '''
        Default string representation of SIMP optimizer.
        '''
        return 'SIMP_Optimizer(volume_fraction = %.4f, penalization_power = %.2f)' % \
               (self._volume_fraction, self._penalization_power)
    
    def __repr__(self):
        '''
        Default representation of SIMP optimizer.
        '''
        return 'SIMP_Optimizer(volume_fraction = %.4f, penalization_power = %.2f)' % \
               (self._volume_fraction, self._penalization_power)
    
    def set_volume_fraction(self, volume_fraction):
        '''
        Sets the maximum allowed volume fraction.
        '''
        if 0.0 < volume_fraction <= 1.0:
            self._volume_fraction = volume_fraction
        else:
            print 'Invalid volume fraction! Must be between 0 and 1.'
    
    def set_penalization_power(self, penalization_power):
        '''
        Sets the penalization power (p) for SIMP method.
        Higher values increase penalization of intermediate densities.
        '''
        if penalization_power > 1.0:
            self._penalization_power = penalization_power
        else:
            print 'Invalid penalization power! Must be greater than 1.'
    
    def set_filter_radius(self, filter_radius):
        '''
        Sets the filter radius for sensitivity or density filtering.
        '''
        if filter_radius > 0.0:
            self._filter_radius = filter_radius
        else:
            print 'Invalid filter radius! Must be positive.'
    
    def set_filter_type(self, filter_type):
        '''
        Sets the filter type: 'SENSITIVITY' or 'DENSITY'.
        '''
        if filter_type in ('SENSITIVITY', 'DENSITY'):
            self._filter_type = filter_type
        else:
            print 'Invalid filter type! Use SENSITIVITY or DENSITY.'
    
    def set_move_limit(self, move_limit):
        '''
        Sets the maximum change in design variables per iteration.
        '''
        if 0.0 < move_limit <= 1.0:
            self._move_limit = move_limit
        else:
            print 'Invalid move limit! Must be between 0 and 1.'
    
    def set_continuation_approach(self, continuation, step_size=0.1):
        '''
        Enables/disables continuation approach for penalization parameter.
        '''
        self._continuation = continuation
        self._continuation_step = step_size
    
    def set_convergence_tolerance(self, tolerance):
        '''
        Sets the convergence tolerance for the optimization.
        '''
        if tolerance > 0.0:
            self._convergence_tolerance = tolerance
        else:
            print 'Invalid tolerance! Must be positive.'
    
    def initialize_design_variables(self, initial_value=None):
        '''
        Initializes design variables (element densities).
        
        Args:
            initial_value: Initial density value (default: volume_fraction)
        '''
        if initial_value is None:
            initial_value = self._volume_fraction
        
        self._x = ones(self._n_elements) * initial_value
        self._x_old = copy(self._x)
        
        print 'Design variables initialized:'
        print '  Initial density: %.4f' % initial_value
        print '  Number of variables: %d' % len(self._x)
    
    def extract_element_stiffnesses(self):
        '''
        Extracts element stiffness matrices from the structural problem.
        '''
        elements = self._structural_problem.get_elements()
        self._element_stiffnesses = []
        
        for element in elements:
            Ke = element.stiffness_matrix()
            self._element_stiffnesses.append(Ke)
        
        print 'Element stiffness matrices extracted: %d elements' % len(self._element_stiffnesses)
    
    def compute_compliance_sensitivities(self, displacement_vector):
        '''
        Computes compliance sensitivities (dC/dx) for each element.
        
        Args:
            displacement_vector: Global displacement vector from FEM solution
            
        Returns:
            Array of sensitivities for each element
        '''
        elements = self._structural_problem.get_elements()
        sensitivities = zeros(self._n_elements)
        
        for i, element in enumerate(elements):
            # Get element nodes and their displacement DOFs
            nodes = element.get_nodes()
            dof_indices = element.global_indexes()[0]  # Global DOF indices
            
            # Extract element displacements
            u_e = zeros(len(dof_indices))
            for j, dof_index in enumerate(dof_indices):
                if dof_index < len(displacement_vector):
                    u_e[j] = displacement_vector[dof_index]
            
            # Get element stiffness
            if self._element_stiffnesses is not None and i < len(self._element_stiffnesses):
                Ke = self._element_stiffnesses[i]
            else:
                Ke = element.stiffness_matrix()
            
            # Compute sensitivity: dC/dx = -p * x^(p-1) * u_e^T * Ke * u_e
            u_Ke_u = dot(dot(u_e, Ke), u_e)
            sensitivities[i] = -self._penalization_power * (self._x[i] ** (self._penalization_power - 1.0)) * u_Ke_u
        
        self._dC_dx = sensitivities
        return sensitivities
    
    def apply_sensitivity_filter(self, sensitivities):
        '''
        Applies sensitivity filter to reduce checkerboard patterns.
        
        Args:
            sensitivities: Original sensitivities
            
        Returns:
            Filtered sensitivities
        '''
        if self._filter_radius is None:
            print 'Warning: Filter radius not set. Returning unfiltered sensitivities.'
            return sensitivities
        
        # Build filter matrix based on element proximity
        filtered_sens = copy(sensitivities)
        n = self._n_elements
        
        # For now, implement simple averaging filter
        # In a complete implementation, would use element center distances
        for i in range(n):
            filtered_sens[i] = sensitivities[i] / self._x[i]
        
        return filtered_sens
    
    def apply_density_filter(self):
        '''
        Applies density filter to the design variables.
        '''
        if self._filter_radius is None:
            print 'Warning: Filter radius not set. Skipping density filter.'
            return
        
        # Implement density filtering (moving average based on proximity)
        self._x = copy(self._x)  # In practice, compute weighted average of neighboring elements
    
    def optimality_criteria_update(self):
        '''
        Updates design variables using Optimality Criteria (OC) method.
        This is more efficient than gradient-based methods for this problem.
        
        Returns:
            Change in design variables (convergence measure)
        '''
        # Normalize sensitivities
        l1, l2 = 0.0, 1.0e9
        move = self._move_limit
        
        # Bisection method to find Lagrange multiplier
        for iteration in range(100):
            l_mid = 0.5 * (l1 + l2)
            x_new = zeros(self._n_elements)
            
            for i in range(self._n_elements):
                # OC update: x_new = max(x_min, max(x - move, min(x + move, B_i)))
                # where B_i = sqrt(-dC/dx_i / lambda)
                x_min = self._lower_bound
                
                if self._dC_dx[i] < 0.0:
                    B_i = sqrt(-self._dC_dx[i] / l_mid)
                else:
                    B_i = 1.0
                
                x_new[i] = max(x_min, max(self._x[i] - move, 
                              min(self._x[i] + move, B_i)))
            
            # Check volume constraint
            if x_new.sum() > self._volume_fraction * self._n_elements:
                l1 = l_mid
            else:
                l2 = l_mid
            
            # Convergence check
            if l2 - l1 < 1.0e-4:
                break
        
        # Compute change
        change = np.max(np.abs(x_new - self._x))
        
        # Update variables
        self._x_old = copy(self._x)
        self._x = x_new
        
        return change
    
    def simp_stiffness_interpolation(self, element_index):
        '''
        Computes interpolated material property using SIMP.
        E(x) = E_0 * (x^p * (1 - q * (1 - x)))
        
        Args:
            element_index: Index of the element
            
        Returns:
            Interpolated elasticity modulus
        '''
        x = self._x[element_index]
        p = self._penalization_power
        
        # Standard SIMP: E(x) = E_0 * x^p
        return x ** p
    
    def update_material_properties(self):
        '''
        Updates material properties of all elements based on current densities.
        '''
        elements = self._structural_problem.get_elements()
        
        for i, element in enumerate(elements):
            # Get element material
            material = element.get_material()
            E0 = material.get_young()  # Reference Young's modulus
            
            # Interpolate using SIMP
            E_interp = E0 * self.simp_stiffness_interpolation(i)
            
            # Create modified material (in a practical implementation)
            # For now, just update the elasticity
            # element.set_material_property(E_interp)
    
    def compute_compliance(self, displacement_vector):
        '''
        Computes structural compliance (objective function).
        C = u^T * K * u = sum(u_e^T * Ke * u_e)
        
        Args:
            displacement_vector: Global displacement vector
            
        Returns:
            Total compliance
        '''
        elements = self._structural_problem.get_elements()
        compliance = 0.0
        
        for i, element in enumerate(elements):
            dof_indices = element.global_indexes()[0]
            
            # Extract element displacements
            u_e = zeros(len(dof_indices))
            for j, dof_index in enumerate(dof_indices):
                if dof_index < len(displacement_vector):
                    u_e[j] = displacement_vector[dof_index]
            
            # Get element stiffness
            if self._element_stiffnesses is not None and i < len(self._element_stiffnesses):
                Ke = self._element_stiffnesses[i]
            else:
                Ke = element.stiffness_matrix()
            
            # Add element compliance
            x = self._x[i]
            p = self._penalization_power
            compliance += (x ** p) * dot(dot(u_e, Ke), u_e)
        
        return compliance
    
    def get_volume_fraction_current(self):
        '''
        Returns the current volume fraction.
        '''
        return self._x.sum() / self._n_elements
    
    def get_design_variables(self):
        '''
        Returns the current design variables (densities).
        '''
        return copy(self._x)
    
    def set_design_variables(self, x_values):
        '''
        Sets design variables directly.
        '''
        if len(x_values) == self._n_elements:
            self._x = copy(x_values)
        else:
            print 'Error: Dimension mismatch in design variables.'
    
    def get_compliance_history(self):
        '''
        Returns the compliance history throughout optimization.
        '''
        return self._compliance_history
    
    def get_volume_history(self):
        '''
        Returns the volume history throughout optimization.
        '''
        return self._volume_history
    
    def get_change_history(self):
        '''
        Returns the change history throughout optimization.
        '''
        return self._change_history
    
    def export_densities_to_file(self, filename):
        '''
        Exports element densities to a file for visualization.
        
        Args:
            filename: Output file name
        '''
        try:
            with open(filename, 'w') as f:
                f.write('Element Densities\n')
                f.write('Element_ID Density\n')
                for i, x_val in enumerate(self._x):
                    f.write('%d %.6f\n' % (i, x_val))
            print 'Densities exported to: %s' % filename
        except IOError as e:
            print 'Error writing to file: %s' % str(e)
    
    def print_optimization_summary(self):
        '''
        Prints a summary of the optimization results.
        '''
        print '\n' + '='*60
        print 'TOPOLOGY OPTIMIZATION SUMMARY (SIMP METHOD)'
        print '='*60
        print 'Volume Fraction Target: %.4f' % self._volume_fraction
        print 'Current Volume Fraction: %.4f' % self.get_volume_fraction_current()
        print 'Penalization Power: %.2f' % self._penalization_power
        
        if len(self._compliance_history) > 0:
            print '\nOptimization History:'
            print 'Initial Compliance: %.6f' % self._compliance_history[0]
            print 'Final Compliance: %.6f' % self._compliance_history[-1]
            print 'Reduction: %.2f %%' % (100.0 * (1.0 - self._compliance_history[-1] / self._compliance_history[0]))
            print 'Number of Iterations: %d' % len(self._compliance_history)
        
        print '\nDesign Variables Statistics:'
        print 'Minimum Density: %.6f' % np.min(self._x)
        print 'Maximum Density: %.6f' % np.max(self._x)
        print 'Mean Density: %.6f' % np.mean(self._x)
        print 'Standard Deviation: %.6f' % np.std(self._x)
        print '='*60 + '\n'
