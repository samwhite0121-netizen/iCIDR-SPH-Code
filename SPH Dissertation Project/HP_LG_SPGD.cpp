// C++ includes.
#include <omp.h>
#include <vector>
#include <string>
#include <iostream>
#include <random>
#include <cmath>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <stdexcept>
#include "robin_hood.h"


/*
 ____                        _   _              _ 
/ ___| _ __ ___   ___   ___ | |_| |__   ___  __| |
\___ \| '_ ` _ \ / _ \ / _ \| __| '_ \ / _ \/ _` |
 ___) | | | | | | (_) | (_) | |_| | | |  __/ (_| |
|____/|_| |_| |_|\___/ \___/_\__|_| |_|\___|\__,_|
 ____            _          _
|  _ \ __ _ _ __| |_(_) ___| | ___                
| |_) / _` | '__| __| |/ __| |/ _ \               
|  __/ (_| | |  | |_| | (__| |  __/               
|_|   \__,_|_|   \__|_|\___|_|\___|     
  ____                       _                
 / ___|_ __ __ _ _ __  _   _| | __ _ _ __     
| |  _| '__/ _` | '_ \| | | | |/ _` | '__|    
| |_| | | | (_| | | | | |_| | | (_| | |       
 \____|_|  \__,_|_| |_|\__,_|_|\__,_|_|  
 ____     
|  _ \ _   _ _ __   __ _ _ __ ___ (_) ___ ___ 
| | | | | | | '_ \ / _` | '_ ` _ \| |/ __/ __|
| |_| | |_| | | | | (_| | | | | | | | (__\__ \
|____/ \__, |_| |_|\__,_|_| |_| |_|_|\___|___/
       |___/        
       
*/

// A code that simulates 2D dense granular flows using the iCIDR rheology with a Smoothed Particle Hydrodynamics approach.


// ==================== Particle Data Structures ====================

// A struct for a dynamic particle. The density can change due to the varying particle volume.
struct Particle 
{
    // Particle motion vectors.
    double position[2] = {0 ,0};                          // Particle position.
    double velocity[2] = {0, 0};                          // Particle velocity.
    double acceleration[2] = {0, 0};                      // Particle acceleration.
    double temp_position[2] = {0, 0};                     // Temporary predicted position.
    double temp_velocity[2] = {0, 0};                     // Temporary predicted velocity.
    double temp_acceleration[2] = {0, 0};                 // Temporary predicted acceleration.

    // SPH particle parameters.
    double density;                                       // Current particle density.
    double temp_density;                                  // Temporary predicted density.
    double h;                                             // Smoothing length.
    double mass;                                          // Particle mass (fixed).

    // Particle neighbours.
    std::vector<int> QueryIDs;                            // Neighbour indices.
    std::vector<int> Temp_QueryIDs;                       // Predicted neighbour indices.

    // Solids volume fractions.
    constexpr double phi()
    {
        return density / grain_density;
    }

    constexpr double temp_phi()
    {
        return temp_density / grain_density;
    }

    // Local particle physics update quantities.
    double L[4] = {0, 0, 0, 0};                          // Kernel gradient normalisation matrix.  
    double Beta[3] = {0, 0, 0};                          // Kernel normalisation coefficients.
    double S[4] = {0, 0, 0, 0};                          // Deviatroic rate of strain tensor.
    double sigma[4] = {0, 0, 0, 0};                      // Stress.
    double div_v = 0;                                    // Divergence.
    double C = 0;                                        // Local sound speed.
    double Density_Grad[2] = {0, 0};                     // Density gradient.
    double Pressure;

    // Friction and stress parameters.
    double mu_s;                                         // Static friction coefficient.
    double mu_d;                                         // Dynamic friction coefficient.
    double I_0;                                          // Initial inertial number.
    double phi_c;                                        // Critical packing fraction.
    double phi_min;                                      // Minimum packing fraction.
    double I_star;                                       // Material parameter.
    double d;                                            // Grain diameter in metres.
    double grain_density;                                // Intrinsic density of the grain.

    // Particle shifting variables.
    double type;                                         // Current flow type for the particle: 1) free surface, 2) free-surface vicinity, 3) bulk-flow.
    double prev_position[2];                             // Pre-shift position.

    // Verlet list update variables.
    double map_pos[2] = {0, 0};                          // Physical position of the particle at the last map update.
    double temp_map_pos[2] = {0, 0};                     // Predicted position of the particle at the last map update.
};

// A custom spatial hash map using the robin hood header.
class Spatial_Hash 
{
public:

    double spacing;
    double tau; // Search radius increase factor.
    robin_hood::unordered_map<long long int, std::vector<int>> map;

    Spatial_Hash(const double Support_Radius, const double tau)
        : spacing(tau * Support_Radius),
          tau(tau) {}

    // Generate hash key given integer inputs.
    constexpr long int Hash_Coord(int xi, int yi)
    {
        return (xi * 73856093L) ^ (yi * 19349663L);
    }

    // Compute cell integer coordinates.
    constexpr int Int_Coord(double coord)
    {
        return floor(coord / spacing);
    }

    // Generate hash key given an arbitrary position input.
    constexpr long long int Hash_Key(const double Position[2])
    {
        return Hash_Coord(Int_Coord(Position[0]), Int_Coord(Position[1]));
    }


    // Populate empty map.
    void Create_Map(std::vector<Particle>& Particles)
    {
        map.clear();
        for (int i = 0; i < Particles.size(); i++)
        {
            long int key = Hash_Key(Particles[i].position);
            map[key].emplace_back(i);
        }
    }

    // Populate empty map using temporary positions.
    void Create_Temp_Map(std::vector<Particle>& Particles)
    {
        map.clear();
        for (int i = 0; i < Particles.size(); i++)
        {
            long int key = Hash_Key(Particles[i].temp_position);
            map[key].emplace_back(i);
        }
    }

    // Query a position to find its neighbours.
    void Query(const int idx, std::vector<int>& QueryIDs, const std::vector<Particle>& Particles)
    {
        int xi = floor(Particles[idx].position[0] / spacing);
        int yi = floor(Particles[idx].position[1] / spacing);

        for (int dx = -1; dx <= 1; dx++)
        {
            for (int dy = -1; dy <= 1; dy++)
            {
                // Generate new cell hash key.
                long long int h = Hash_Coord(xi + dx, yi + dy);

                // Search for the key h within the map.
                auto it = map.find(h); // it is a pair containing the hash key and a vector of particles indices.

                // Apend the query IDs vector if h is present in the map.
                if (it != map.end())
                {
                    for (int neighbour_idx : it->second) // Range based loop over the indices.
                    {
                        // Prevents a particle becoming its own neighbour.
                        if (neighbour_idx == idx) continue;

                        // Compute squared distance.
                        double x_diff = Particles[idx].position[0] - Particles[neighbour_idx].position[0];
                        double y_diff = Particles[idx].position[1] - Particles[neighbour_idx].position[1];
                        
                        // Find neighbours within an extended Wendland C^2 support radius 2 * tau * h.
                        if (x_diff * x_diff + y_diff * y_diff <= 4 * tau * tau * Particles[idx].h * Particles[idx].h)
                        {
                            QueryIDs.emplace_back(neighbour_idx);
                        }
                    }
                }
            }
        }
    }

    // Query a temporary position to find its neighbours.
    void Temp_Query(const int idx, std::vector<int>& Temp_QueryIDs, const std::vector<Particle>& Particles)
    {
        int xi = floor(Particles[idx].temp_position[0] / spacing);
        int yi = floor(Particles[idx].temp_position[1] / spacing);

        for (int dx = -1; dx <= 1; dx++)
        {
            for (int dy = -1; dy <= 1; dy++)
            {
                // Generate new cell hash key.
                long long int h = Hash_Coord(xi + dx, yi + dy);

                // Search for the key h within the map.
                auto it = map.find(h); // it is a pair containing the hash key and a vector of particles indices.

                // Apend the query IDs vector if h is present in the map.
                if (it != map.end())
                {
                    for (int neighbour_idx : it->second) // Range based loop over the indices.
                    {
                        // Prevents a particle becoming its own neighbour.
                        if (neighbour_idx == idx) continue;

                        // Compute squared distance.
                        double x_diff = Particles[idx].temp_position[0] - Particles[neighbour_idx].temp_position[0];
                        double y_diff = Particles[idx].temp_position[1] - Particles[neighbour_idx].temp_position[1];
                        
                        // Find neighbours within an extended Wendland C^2 support radius 2 * tau * h.
                        if (x_diff * x_diff + y_diff * y_diff <= 4 * tau * tau * Particles[idx].h * Particles[idx].h)
                        {
                            Temp_QueryIDs.emplace_back(neighbour_idx);
                        }
                    }
                }
            }
        }
    }
};


// ==================== Particle Initialisation and Boundary Creation ====================

// Initialise dynamic particle parameters.
void Initialise_SPH_Particle_Parameters(std::vector<Particle>& Particles, 
                                        const int Boundary_Particles,
                                        const double Initial_Bulk_Density, 
                                        const double Smoothing_Length,
                                        const double Spacing)
{
    for(int i = Boundary_Particles; i < Particles.size(); i++)
    {
        Particles[i].density = Initial_Bulk_Density;
        Particles[i].h = Smoothing_Length;
        Particles[i].mass =  Spacing * Spacing * Initial_Bulk_Density;
    }
}

// Initialise boundary particle parameters.
void Initialise_Boundary_Particle_Parameters(std::vector<Particle>& Particles, 
                                            const int Boundary_Particles,
                                            const double Boundary_Density, 
                                            const double Smoothing_Length,
                                            const double Spacing)
{
    for(int i = 0; i < Boundary_Particles; i++)
    {
        Particles[i].density = Boundary_Density;
        Particles[i].temp_density = Boundary_Density;
        Particles[i].h = Smoothing_Length;
        Particles[i].mass =  Spacing * Spacing * Boundary_Density;
    }
}

// Initialise friction, stress, solids volume, and inertial number parameters.
void Initialise_Grain_Parameters(std::vector<Particle>& Particles, 
                                    const double Grain_Density,
                                    const double Grain_Diameter, 
                                    const double Static_Friction, 
                                    const double Dynamic_Friction, 
                                    const double t0_Inertial_Number,
                                    const double Critical_Solids_Fraction,
                                    const double Material_Parameter)
{
    for(int i = 0; i < Particles.size(); i++)
    {
        Particles[i].grain_density = Grain_Density;
        Particles[i].d = Grain_Diameter;
        Particles[i].mu_s = Static_Friction;
        Particles[i].mu_d = Dynamic_Friction;
        Particles[i].I_0 = t0_Inertial_Number;
        Particles[i].phi_c = Critical_Solids_Fraction;
        Particles[i].I_star = Material_Parameter;
    }
}

// Calculate number of points needed for a sloped boundary.
int Calculate_Horizontal_Boundary_Particles(const double x0, const double x_end, const double Spacing)
{
    // Compute horizontal extent.
    double x_diff = fabs(x_end - x0);

    // Compute and return number of points required to fill the distance.
    return static_cast<int>(ceil(x_diff / Spacing));
}

// Initialise a horizontal row of boundary particles with prescribed spacing from (x0, y0).
void Initialise_Horizontal_Boundary(
    std::vector<Particle>& Particles,
    const int Start_idx,
    const int Boundary_Particles,
    const double Spacing,
    const double x0,
    const double y0)
{
    for (int i = 0; i < Boundary_Particles; ++i)
    {
        int idx = Start_idx + i;

        if (idx >= Particles.size()) break;  // Safety check

        double x = x0 + i * Spacing;
        double y = y0;

        Particles[idx].position[0] = x;
        Particles[idx].position[1] = y;

        Particles[idx].temp_position[0] = x;
        Particles[idx].temp_position[1] = y;
    }
}

int Calculate_Vertical_Boundary_Particles(const double y0, const double y_end, const double Spacing)
{
    // Compute vertical extent.
    double y_diff = fabs(y_end - y0);

    // Compute and return number of points required to fill the distance.
    return static_cast<int>(ceil(y_diff / Spacing));
}

void Initialise_Vertical_Boundary(
    std::vector<Particle>& Particles,
    const int Start_idx,
    const int Boundary_Particles,
    const double Spacing,
    const double x0,
    const double y0)
{
    for (int i = 0; i < Boundary_Particles; ++i)
    {
        int idx = Start_idx + i;

        if (idx >= Particles.size()) break;  // Safety check

        double x = x0;
        double y = y0 + i * Spacing;

        Particles[idx].position[0] = x;
        Particles[idx].position[1] = y;

        Particles[idx].temp_position[0] = x;
        Particles[idx].temp_position[1] = y;
    }
}

int Calculate_Dynamic_Particles(
    double x_start,
    double x_end,
    double start_height,
    double max_height,
    double Spacing)
{
    double length = std::fabs(x_end - x_start);
    double height = std::fabs(max_height - start_height);

    int num_x = static_cast<int>(std::ceil(length / Spacing));
    int num_y = static_cast<int>(std::ceil(height / Spacing));

    return num_x * num_y;
}

void Initialise_Positions_On_Plane(
    std::vector<Particle>& Particles,
    int Start_idx,
    double Spacing,
    double x_start,
    double x_end,
    double y0,
    double start_height,
    double max_height,
    int Dynamic_Particles)
{
    // Width and height of the block.
    const double block_width = x_end - x_start;
    const double block_height = max_height - start_height;

    const int num_x = static_cast<int>(std::ceil(std::abs(block_width) / Spacing));
    const int num_y = static_cast<int>(std::ceil(std::abs(block_height) / Spacing));

    int idx = Start_idx;

    for (int i = 0; i < num_x && idx < Start_idx + Dynamic_Particles; ++i)
    {
        double x = x_start + i * Spacing;

        for (int j = 0; j < num_y && idx < Start_idx + Dynamic_Particles; ++j)
        {
            double y = y0 + start_height + j * Spacing;

            Particles[idx].position[0] = x;
            Particles[idx].position[1] = y;
            ++idx;
        }
    }
}

// A test function to initialise particle velocities.
void Initialise_velocities(std::vector<Particle>& Particles, const int Boundary_Particles)
{
    #pragma omp parallel for 
    for(int i = Boundary_Particles; i < Particles.size(); i++)
    {
        Particles[i].velocity[0] =  3;
        Particles[i].velocity[1] =  0;
    }
}


// ==================== Kernel Functions ====================

// Wendland C2 smoothing kernel for computing discretised field values at a point (x,y).
inline double W(const double dist_sq, const double h)
{   
    // Ratio of inter-particle distance and smoothing length.
    double q = sqrt(dist_sq) / h;

    // Normalisation constant.
    double alpha = 7.0 / (4.0 * 3.1415926535897932 * h * h);

    if (0 <= q && q <= 2.0)
    {
        double value = 1.0 - q / 2.0;

        return alpha * value * value * value * value * (2.0 * q + 1.0);
    }
    else
    {
        return 0;
    }
}

// Gradient of the Wendland C2 smoothing kernel evaluated at (x,y); assumes the gradient is initialised to (0,0).
inline void GradW(const double x, const double y, const double dist_sq, const double h, double GradW[2])
{
    // Ratio of inter-particle distance and smoothing length.
    double q = sqrt(dist_sq) / h;

    // Normalisation constant.
    double alpha = 7.0 / (4.0 * 3.1415926535897932 * h * h);

    if (0 <= q && q <= 2.0)
    {   
        double value = 1.0 - q / 2.0;

        // W'(r)/r with r = qh.
        double W_prime_over_r = -(5.0 * alpha) / (h * h) * value * value * value;

        // Update gradient components.
        GradW[0] = W_prime_over_r * x;
        GradW[1] = W_prime_over_r * y;
    }
}

// Renormalise the gradient - essentially a 2D matrix-vector multiplication.
inline void Normalise_Grad(const double L[4], double GradW[2])
{
    // Normalise and update gradient components.
    double W_x = L[0] * GradW[0] + L[1] * GradW[1];
    double W_y = L[2] * GradW[0] + L[3] * GradW[1];

    GradW[0] = W_x;
    GradW[1] = W_y;
}

// Compute the flat-packed gradient renormalisation matrix in format: [L_11, L_12, L_21, L_22] for all particles using a predictor corrector scheme - ensures C^1 consistency, and the Compute kernel renormalisation coefficient vectors.
void Compute_L_matrices_and_Beta_Vectors(std::vector<Particle>& Particles, const int Boundary_Particles)
{
    #pragma omp parallel for
    for(int i = 0; i < Particles.size(); i++)
    {
        // Initialise L (inverse) matrix components.
        double L_inv_11 = 0, L_inv_12 = 0, L_inv_21 = 0, L_inv_22 = 0;

        // Fallback Shepard renormalisation sum.
        double sum = 0;

        // Initialise flat-packed MLS correction matrix (A = [A_11, A_12, A_13, A_21, A_22, ...]).
        double A[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

        // Compute L matrix components.
        for(int j = 0; j < Particles[i].QueryIDs.size(); j++)
        {   
            int Neighbour_idx = Particles[i].QueryIDs[j];

            // Compute relative position components.
            double x_diff = Particles[i].position[0] - Particles[Neighbour_idx].position[0];
            double y_diff = Particles[i].position[1] - Particles[Neighbour_idx].position[1];

            // Compute inter-particle distance squared.
            double dist_sq = x_diff * x_diff + y_diff * y_diff;

            // Skip computation if the particle is outside the support radius.
            if(dist_sq > 4 * Particles[i].h * Particles[i].h) continue;

            // Compute neighbour volume.
            double volume = Particles[Neighbour_idx].mass / Particles[Neighbour_idx].density;

            // Compute L matrices for fluid particles only.
            if(i >= Boundary_Particles)
            {
                // Initialise and compute the gradient.
                double gradW[2] = {0, 0};
                GradW(x_diff, y_diff, dist_sq, Particles[i].h, gradW);

                L_inv_11 += -x_diff * gradW[0] * volume;
                L_inv_12 += -x_diff * gradW[1] * volume;
                L_inv_21 += -y_diff * gradW[0] * volume;
                L_inv_22 += -y_diff * gradW[1] * volume;
            }

            // Skip extrapolating other boundary particles.
            if(Neighbour_idx < Boundary_Particles) continue;
            
            // Compute kernel weight and volume product.
            double WV = W(dist_sq, Particles[i].h) * volume;

            // Update Shepard renormalisation sum.
            sum += WV;

            // Update flat-packed correction matrix components (symmetric).
            A[0] += WV;
            A[1] += x_diff * WV;
            A[2] += y_diff * WV;

            A[4] += x_diff * x_diff * WV;
            A[5] += x_diff * y_diff * WV;
            A[8] += y_diff * y_diff * WV;
        }

        // Complete symmetric matrix entries.
        A[3] = A[1];
        A[6] = A[2];
        A[7] = A[5];

        // Compute determinant of the L (inverse) matrix.
        double det_L_inv = L_inv_11 * L_inv_22 - L_inv_12 * L_inv_21;

        if(fabs(det_L_inv) < 1e-12)
        {   
            // If the matrix is singular, return the identity.
            Particles[i].L[0] = 1.0;
            Particles[i].L[1] = 0.0;
            Particles[i].L[2] = 0.0;
            Particles[i].L[3] = 1.0;
        }
        else
        {
            // Compute the reciprocal of the determinant.
            double det_L_inv_reciprocal = 1.0 / det_L_inv;

            // Return L in flat-packed form.
            Particles[i].L[0] = det_L_inv_reciprocal *  L_inv_22;
            Particles[i].L[1] = det_L_inv_reciprocal * -L_inv_12;
            Particles[i].L[2] = det_L_inv_reciprocal * -L_inv_21;
            Particles[i].L[3] = det_L_inv_reciprocal *  L_inv_11;
        }

        // Check if A is singular.
        double det_A = A[0]*(A[4]*A[8] - A[5]*A[7]) - A[1]*(A[3]*A[8] - A[5]*A[6]) + A[2]*(A[3]*A[7] - A[4]*A[6]);

        if ((std::fabs(det_A) < 1e-12) && sum > 1e-12)
        {
            // Fallback to Shepard-normalised kernel.
            Particles[i].Beta[0] = 1 / sum;
            Particles[i].Beta[1] = 0;
            Particles[i].Beta[2] = 0;
        }
        else if ((std::fabs(det_A) < 1e-12) && sum <= 1e-12)
        {
            // Fallback to unnormalised kernel.
            Particles[i].Beta[0] = 1;
            Particles[i].Beta[1] = 0;
            Particles[i].Beta[2] = 0;
        }
        else
        {
            // Use full MLS inverse.
            Particles[i].Beta[0] =  (A[4]*A[8] - A[5]*A[7]) / det_A;
            Particles[i].Beta[1] = -(A[3]*A[8] - A[5]*A[6]) / det_A;
            Particles[i].Beta[2] =  (A[3]*A[7] - A[4]*A[6]) / det_A;
        }
    }
}
void Compute_Temp_L_matrices_and_Beta_Vectors(std::vector<Particle>& Particles, const int Boundary_Particles)
{
    #pragma omp parallel for
    for(int i = 0; i < Particles.size(); i++)
    {
        // Initialise L (inverse) matrix components.
        double L_inv_11 = 0, L_inv_12 = 0, L_inv_21 = 0, L_inv_22 = 0;

        // Fallback Shepard renormalisation sum.
        double sum = 0;

        // Initialise flat-packed MLS correction matrix (A = [A_11, A_12, A_13, A_21, A_22, ...]).
        double A[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

        // Compute L matrix components.
        for(int j = 0; j < Particles[i].Temp_QueryIDs.size(); j++)
        {   
            int Neighbour_idx = Particles[i].Temp_QueryIDs[j];

            // Compute relative position components.
            double x_diff = Particles[i].temp_position[0] - Particles[Neighbour_idx].temp_position[0];
            double y_diff = Particles[i].temp_position[1] - Particles[Neighbour_idx].temp_position[1];

            // Compute inter-particle distance squared.
            double dist_sq = x_diff * x_diff + y_diff * y_diff;

            // Skip computation if the particle is outside the support radius.
            if(dist_sq > 4 * Particles[i].h * Particles[i].h) continue;

            // Compute neighbour volume.
            double volume = Particles[Neighbour_idx].mass / Particles[Neighbour_idx].temp_density;

            // Compute L matrices for fluid particles only.
            if(i >= Boundary_Particles)
            {
                // Initialise and compute the gradient.
                double gradW[2] = {0, 0};
                GradW(x_diff, y_diff, dist_sq, Particles[i].h, gradW);

                L_inv_11 += -x_diff * gradW[0] * volume;
                L_inv_12 += -x_diff * gradW[1] * volume;
                L_inv_21 += -y_diff * gradW[0] * volume;
                L_inv_22 += -y_diff * gradW[1] * volume;
            }

            // Skip extrapolating other boundary particles.
            if(Neighbour_idx < Boundary_Particles) continue;
            
            // Compute kernel weight and volume product.
            double WV = W(dist_sq, Particles[i].h) * volume;

            // Update Shepard renormalisation sum.
            sum += WV;

            // Update flat-packed correction matrix components (symmetric).
            A[0] += WV;
            A[1] += x_diff * WV;
            A[2] += y_diff * WV;

            A[4] += x_diff * x_diff * WV;
            A[5] += x_diff * y_diff * WV;
            A[8] += y_diff * y_diff * WV;
        }

        // Complete symmetric matrix entries.
        A[3] = A[1];
        A[6] = A[2];
        A[7] = A[5];

        // Compute determinant of the L (inverse) matrix.
        double det_L_inv = L_inv_11 * L_inv_22 - L_inv_12 * L_inv_21;

        if(fabs(det_L_inv) < 1e-12)
        {   
            // If the matrix is singular, return the identity.
            Particles[i].L[0] = 1.0;
            Particles[i].L[1] = 0.0;
            Particles[i].L[2] = 0.0;
            Particles[i].L[3] = 1.0;
        }
        else
        {
            // Compute the reciprocal of the determinant.
            double det_L_inv_reciprocal = 1.0 / det_L_inv;

            // Return L in flat-packed form.
            Particles[i].L[0] = det_L_inv_reciprocal *  L_inv_22;
            Particles[i].L[1] = det_L_inv_reciprocal * -L_inv_12;
            Particles[i].L[2] = det_L_inv_reciprocal * -L_inv_21;
            Particles[i].L[3] = det_L_inv_reciprocal *  L_inv_11;
        }

        // Check if A is singular.
        double det_A = A[0]*(A[4]*A[8] - A[5]*A[7]) - A[1]*(A[3]*A[8] - A[5]*A[6]) + A[2]*(A[3]*A[7] - A[4]*A[6]);

        if ((std::fabs(det_A) < 1e-12) && sum > 1e-12)
        {
            // Fallback to Shepard-normalised kernel.
            Particles[i].Beta[0] = 1 / sum;
            Particles[i].Beta[1] = 0;
            Particles[i].Beta[2] = 0;
        }
        else if ((std::fabs(det_A) < 1e-12) && sum <= 1e-12)
        {
            // Fallback to unnormalised kernel.
            Particles[i].Beta[0] = 1;
            Particles[i].Beta[1] = 0;
            Particles[i].Beta[2] = 0;
        }
        else
        {
            // Use full MLS inverse.
            Particles[i].Beta[0] =  (A[4]*A[8] - A[5]*A[7]) / det_A;
            Particles[i].Beta[1] = -(A[3]*A[8] - A[5]*A[6]) / det_A;
            Particles[i].Beta[2] =  (A[3]*A[7] - A[4]*A[6]) / det_A;
        }
    }
}


// ==================== Neighbour Location ====================

// Compute all particles' neighbours within the specified support radius.
void Find_Neighbours(std::vector<Particle>& Particles, Spatial_Hash& map)
{
    #pragma omp parallel for 
    for(int i = 0; i < Particles.size(); i++)
    {   
        // Clear the current neighbour IDs.
        Particles[i].QueryIDs.clear();

        // Find the neighbours of particle i.
        map.Query(i, Particles[i].QueryIDs, Particles);

        // Update map-update position.
        Particles[i].map_pos[0] = Particles[i].position[0];
        Particles[i].map_pos[1] = Particles[i].position[1];
    }
}

// Compute all particles' temporary neighbours.
void Find_Temp_Neighbours(std::vector<Particle>& Particles, Spatial_Hash& map)
{
    #pragma omp parallel for 
    for(int i = 0; i < Particles.size(); i++)
    {   
        // Clear the current neighbour IDs.
        Particles[i].Temp_QueryIDs.clear();

        // Find the neighbours of particle i.
        map.Temp_Query(i, Particles[i].Temp_QueryIDs, Particles);

        // Update map-update position.
        Particles[i].temp_map_pos[0] = Particles[i].temp_position[0];
        Particles[i].temp_map_pos[1] = Particles[i].temp_position[1];
    }
}


// ==================== Physics Calculations ====================

// Compute the flat-packed rate of deviatoric strain tensor S in format: [S_11, S_12, S_21, S_22] and the density gradient for all dynamic particles.
void Compute_Physics_Update_Quantities(std::vector<Particle>& Particles, const int Boundary_Particles)
{
    #pragma omp parallel for
    for(int i = Boundary_Particles; i < Particles.size(); i ++)
    {
        // Initialise velocity gradient tensor components.
        double dV_11 = 0, dV_12 = 0, dV_21 = 0, dV_22 = 0;

        // Initialise density gradient components.
        double DG_1 = 0, DG_2 = 0;

        for(int j = 0; j < Particles[i].QueryIDs.size(); j++)
        {
                int Neighbour_idx = Particles[i].QueryIDs[j];

                // -------------------
                // KERNEL GRADIENT CALCULATIONS
                // -------------------

                // Compute relative position components.
                double x_diff = Particles[i].position[0] - Particles[Neighbour_idx].position[0]; // Use x_i - x_j for the position.
                double y_diff = Particles[i].position[1] - Particles[Neighbour_idx].position[1];

                // Compute inter-particle distance squared.
                double dist_sq = x_diff * x_diff + y_diff * y_diff;

                // Skip computation if the particle is outside the support radius.
                if(dist_sq > 4 * Particles[i].h * Particles[i].h) continue;
                    
                // Initialise, compute, and renormalise the kernel gradient.
                double gradW[2] = {0, 0};
                GradW(x_diff, y_diff, dist_sq, Particles[i].h, gradW);
                Normalise_Grad(Particles[i].L, gradW);

                // -------------------
                // SPH PARAMETERS
                // -------------------

                // Cache the densities and mass.
                double rho_i = Particles[i].density;
                double rho_j = Particles[Neighbour_idx].density;
                double m = Particles[Neighbour_idx].mass;

                // Compute neighbour volume.
                double volume = m / rho_j;

                // -------------------
                // VELOCITY GRADIENT TENSOR CALCULATIONS
                // -------------------

                double vx_diff = Particles[Neighbour_idx].velocity[0] - Particles[i].velocity[0]; // Use v_j - v_i for the velocity.
                double vy_diff = Particles[Neighbour_idx].velocity[1] - Particles[i].velocity[1];

                // Compute velocity gradient elements.
                dV_11 += vx_diff * gradW[0] * volume;
                dV_12 += vx_diff * gradW[1] * volume;
                dV_21 += vy_diff * gradW[0] * volume;
                dV_22 += vy_diff * gradW[1] * volume;

                // -------------------
                // DENSITY GRADIENT CALCULATIONS
                // -------------------

                // Compute neighbour density difference.
                double density_diff = rho_j - rho_i;

                // Update density gradient components.
                DG_1 += density_diff * gradW[0] * volume;
                DG_2 += density_diff * gradW[1] * volume;
            }

            // Compute divergence.
            double div_v = dV_11 + dV_22;

            // Update deviatoric strain rate tensor components, for the strain rate, remove the minus div_v terms on the diagonal.
            Particles[i].S[0] = dV_11 - 0.5 * div_v;
            Particles[i].S[1] = 0.5 * (dV_12 + dV_21);
            Particles[i].S[2] = 0.5 * (dV_12 + dV_21);
            Particles[i].S[3] = dV_22 - 0.5 * div_v;

            // Update divergence.
            Particles[i].div_v = div_v;

            // Assign density gradient components.
            Particles[i].Density_Grad[0] = DG_1;
            Particles[i].Density_Grad[1] = DG_2;
        }
}
void Compute_Temp_Physics_Update_Quantities(std::vector<Particle>& Particles, const int Boundary_Particles)
{
    #pragma omp parallel for
    for(int i = Boundary_Particles; i < Particles.size(); i ++)
    {
        // Initialise velocity gradient tensor components.
        double dV_11 = 0, dV_12 = 0, dV_21 = 0, dV_22 = 0;

        // Initialise density gradient components.
        double DG_1 = 0, DG_2 = 0;

        for(int j = 0; j < Particles[i].Temp_QueryIDs.size(); j++)
        {
                int Neighbour_idx = Particles[i].Temp_QueryIDs[j];

                // -------------------
                // KERNEL GRADIENT CALCULATIONS
                // -------------------

                // Compute relative position components.
                double x_diff = Particles[i].temp_position[0] - Particles[Neighbour_idx].temp_position[0]; // Use x_i - x_j for the position.
                double y_diff = Particles[i].temp_position[1] - Particles[Neighbour_idx].temp_position[1];

                // Compute inter-particle distance squared.
                double dist_sq = x_diff * x_diff + y_diff * y_diff;

                // Skip computation if the particle is outside the support radius.
                if(dist_sq > 4 * Particles[i].h * Particles[i].h) continue;
                    
                // Initialise, compute, and renormalise the kernel gradient.
                double gradW[2] = {0, 0};
                GradW(x_diff, y_diff, dist_sq, Particles[i].h, gradW);
                Normalise_Grad(Particles[i].L, gradW);

                // -------------------
                // SPH PARAMETERS
                // -------------------

                // Cache the densities and mass.
                double rho_i = Particles[i].temp_density;
                double rho_j = Particles[Neighbour_idx].temp_density;
                double m = Particles[Neighbour_idx].mass;

                // Compute neighbour volume.
                double volume = m / rho_j;

                // -------------------
                // VELOCITY GRADIENT TENSOR CALCULATIONS
                // -------------------

                double vx_diff = Particles[Neighbour_idx].temp_velocity[0] - Particles[i].temp_velocity[0]; // Use v_j - v_i for the velocity.
                double vy_diff = Particles[Neighbour_idx].temp_velocity[1] - Particles[i].temp_velocity[1];

                // Compute velocity gradient elements.
                dV_11 += vx_diff * gradW[0] * volume;
                dV_12 += vx_diff * gradW[1] * volume;
                dV_21 += vy_diff * gradW[0] * volume;
                dV_22 += vy_diff * gradW[1] * volume;

                // -------------------
                // DENSITY GRADIENT CALCULATIONS
                // -------------------

                // Compute neighbour density difference.
                double density_diff = rho_j - rho_i;

                // Update density gradient components.
                DG_1 += density_diff * gradW[0] * volume;
                DG_2 += density_diff * gradW[1] * volume;
            }

            // Compute divergence.
            double div_v = dV_11 + dV_22;

            // Update deviatoric strain rate tensor components, for the strain rate, remove the minus div_v terms on the diagonal.
            Particles[i].S[0] = dV_11 - 0.5 * div_v;
            Particles[i].S[1] = 0.5 * (dV_12 + dV_21);
            Particles[i].S[2] = 0.5 * (dV_12 + dV_21);
            Particles[i].S[3] = dV_22 - 0.5 * div_v;

            // Update divergence.
            Particles[i].div_v = div_v;

            // Assign density gradient components.
            Particles[i].Density_Grad[0] = DG_1;
            Particles[i].Density_Grad[1] = DG_2;
        }
}

// Compute global max speed.
double Compute_Max_Speed(std::vector<Particle>& Particles, const int Boundary_Particles)
{
    // Initialise max speed.
    double v_max = 0.0;

    // Loop through particles to find maximum.
    for(int i = 0; i < Particles.size(); i++)
    {
        // Compute current particle speed squared.
        double v_current = Particles[i].velocity[0] * Particles[i].velocity[0] + Particles[i].velocity[1] * Particles[i].velocity[1];

        // Check if the current speed is larger than the maximum.
        if(v_max < v_current)
        {
            v_max = v_current;
        }
    }

    return sqrt(v_max);
}

// Find the inertial number in terms of the solids volume fraction.
inline double Compute_Psi(const double phi, const double phi_c, const double phi_min, const double I_star)
{
    return I_star * (phi_c - phi + 1e-12) / (phi - phi_min + 1e-12);
}

// Find the friction coefficient as a function of Psi.
inline double Compute_mu(const double Psi, const double I_0, const double mu_s, const double mu_d)
{
    return mu_s + (mu_d - mu_s) / (I_0 / Psi + 1);
}

// Return the second invariant squared (defined as tr[T^2]/2) of a 2x2 tensor in the format [T_11, T_12, T_21, T_22].
inline double Scnd_Inv_Sq(double T[4])
{
    return 0.5 * (T[0] * T[0] + T[3] * T[3] + 2.0 * T[1] * T[2]) ;
}

// Compute the flat-packed stresses in the format [sigma_11, sigma_12, sigma_21, sigma_22] for all particles using a predictor-corrector scheme. 
// NOTE - we need to recompute the deviatoric rate of strain tensors between steps.
void Compute_Stress(std::vector<Particle>& Particles, const int Boundary_Particles)
{
    #pragma omp parallel for
    for(int i = Boundary_Particles; i < Particles.size(); i++)
    {   
        // Compute the second invariant squared.
        double SI_sq = Scnd_Inv_Sq(Particles[i].S);

        // Compute Psi with particle packing fraction.
        double Psi = Compute_Psi(Particles[i].phi(), Particles[i].phi_c, Particles[i].phi_min, Particles[i].I_star);

        // Compute friction coefficient mu.
        double mu = Compute_mu(Psi, Particles[i].I_0, Particles[i].mu_s, Particles[i].mu_d);

        // Cache the stress parameters.
        double div_v = Particles[i].div_v;
        double d = Particles[i].d;
        double sqrt_rho_star = sqrt(Particles[i].grain_density);

        // Compute the square root of pressure.
        double sqrt_p = sqrt_rho_star * ((2 * d) / (mu * Psi)) * (sqrt(div_v * div_v + mu * mu * SI_sq) - div_v);

        // Shear stress coefficient.
        double tau_c = (2 * d * sqrt_rho_star * mu) / Psi * sqrt_p;

        // Compute the stress components.
        double p = sqrt_p * sqrt_p;

        if(p > 1e10)
        {   
            std::cout << "The value of p at failure was: " << p << std::endl;
            std::cout << "The value of the density at failure was: " << Particles[i].density << std::endl;
            std::cout << "The value of psi at failure was: " << Psi << std::endl;
            std::cout << "The value of mu at failure was: " << mu << std::endl;
            std::cout << "The value of phi at failure was: " << Particles[i].phi() << std::endl;
            throw std::runtime_error("Large pressure induced model failue.");
        }

        // Compute stress tensor components.
        double sigma_11 = -p + tau_c * Particles[i].S[0];
        double sigma_12 = tau_c * Particles[i].S[1];
        double sigma_21 = tau_c * Particles[i].S[2];
        double sigma_22 = -p + tau_c * Particles[i].S[3];

        // Compute principle stresses (eigenvalues).
        double sqrt_term = sqrt((sigma_11 - sigma_22) * (sigma_11 - sigma_22) + 4.0 * sigma_12 * sigma_21);
        double trace = sigma_11 + sigma_22;
        double l_1 = (trace + sqrt_term) / 2.0;
        double l_2 = (trace - sqrt_term) / 2.0;

        // Compute angle of rotation.
        double theta = 0.5 * atan2(sigma_12 + sigma_21, sigma_11 - sigma_22);

        // Compute principle stress directions (eigenvectors).
        double e_1[2] = {cos(theta), sin(theta)};
        double e_2[2] = {-sin(theta), cos(theta)};

        // Compute eigenvector outer products.
        double e_1_prod[4] = {e_1[0] * e_1[0], e_1[0] * e_1[1], e_1[0] * e_1[1], e_1[1] * e_1[1]};
        double e_2_prod[4] = {e_2[0] * e_2[0], e_2[0] * e_2[1], e_2[0] * e_2[1], e_2[1] * e_2[1]};

        // Compute new principle stresses.
        if (l_1 > 0.0) l_1 = 0.0;
        if (l_2 > 0.0) l_2 = 0.0;

        // Assign new stress components.
        Particles[i].sigma[0] = l_1 * e_1_prod[0] + l_2 * e_2_prod[0];
        Particles[i].sigma[1] = l_1 * e_1_prod[1] + l_2 * e_2_prod[1];
        Particles[i].sigma[2] = l_1 * e_1_prod[2] + l_2 * e_2_prod[2];
        Particles[i].sigma[3] = l_1 * e_1_prod[3] + l_2 * e_2_prod[3];
    }
}
void Compute_Predicted_Stress(std::vector<Particle>& Particles, const int Boundary_Particles)
{
    #pragma omp parallel for
    for(int i = Boundary_Particles; i < Particles.size(); i++)
    {   
        // Compute the second invariant squared.
        double SI_sq = Scnd_Inv_Sq(Particles[i].S);

        // Compute Psi with particle packing fraction.
        double Psi = Compute_Psi(Particles[i].temp_phi(), Particles[i].phi_c, Particles[i].phi_min, Particles[i].I_star);

        // Compute friction coefficient mu.
        double mu = Compute_mu(Psi, Particles[i].I_0, Particles[i].mu_s, Particles[i].mu_d);

        // Cache the stress parameters.
        double div_v = Particles[i].div_v;
        double d = Particles[i].d;
        double sqrt_rho_star = sqrt(Particles[i].grain_density);

        // Compute the square root of pressure.
        double sqrt_p = sqrt_rho_star * ((2 * d) / (mu * Psi)) * (sqrt(div_v * div_v + mu * mu * SI_sq) - div_v);

        // Shear stress coefficient.
        double tau_c = (2 * d * sqrt_rho_star * mu) / Psi * sqrt_p;

        // Compute the stress components.
        double p = sqrt_p * sqrt_p;

        Particles[i].Pressure = p;

        // Compute stress tensor components.
        double sigma_11 = -p + tau_c * Particles[i].S[0];
        double sigma_12 = tau_c * Particles[i].S[1];
        double sigma_21 = tau_c * Particles[i].S[2];
        double sigma_22 = -p + tau_c * Particles[i].S[3];

        // Compute principle stresses (eigenvalues).
        double sqrt_term = sqrt((sigma_11 - sigma_22) * (sigma_11 - sigma_22) + 4.0 * sigma_12 * sigma_21);
        double trace = sigma_11 + sigma_22;
        double l_1 = (trace + sqrt_term) / 2.0;
        double l_2 = (trace - sqrt_term) / 2.0;

        // Compute angle of rotation.
        double theta = 0.5 * atan2(sigma_12 + sigma_21, sigma_11 - sigma_22);

        // Compute principle stress directions (eigenvectors).
        double e_1[2] = {cos(theta), sin(theta)};
        double e_2[2] = {-sin(theta), cos(theta)};

        // Compute eigenvector outer products.
        double e_1_prod[4] = {e_1[0] * e_1[0], e_1[0] * e_1[1], e_1[0] * e_1[1], e_1[1] * e_1[1]};
        double e_2_prod[4] = {e_2[0] * e_2[0], e_2[0] * e_2[1], e_2[0] * e_2[1], e_2[1] * e_2[1]};

        // Compute new principle stresses.
        l_1 = std::min(l_1, 0.0);
        l_2 = std::min(l_2, 0.0);

        // Assign new stress components.
        Particles[i].sigma[0] = l_1 * e_1_prod[0] + l_2 * e_2_prod[0];
        Particles[i].sigma[1] = l_1 * e_1_prod[1] + l_2 * e_2_prod[1];
        Particles[i].sigma[2] = l_1 * e_1_prod[2] + l_2 * e_2_prod[2];
        Particles[i].sigma[3] = l_1 * e_1_prod[3] + l_2 * e_2_prod[3];
    }  
}

// Compute interpolated boundary stresses.
void Compute_Boundary_Stress(std::vector<Particle>& Particles, const int Boundary_particles, const double Slope)
{   
    // Gravitational constant.
    double g = 9.80665;  

    #pragma omp parallel for
    for(int i = 0; i < Boundary_particles; i++)
    {
        // Initialise stress and gravitational effects.
        double sigma_11 = 0, sigma_12 = 0, sigma_21 = 0, sigma_22 = 0, g_stress = 0;

        for(int j = 0; j < Particles[i].QueryIDs.size(); j++)
        {
            int Neighbour_idx = Particles[i].QueryIDs[j];

            // Skip extrapolating stress from other boundary particles.
            if(Neighbour_idx < Boundary_particles) continue;

            // Compute relative position components.
            double x_diff = Particles[i].position[0] - Particles[Neighbour_idx].position[0];
            double y_diff = Particles[i].position[1] - Particles[Neighbour_idx].position[1];

            // Compute inter-particle distance squared.
            double dist_sq = x_diff * x_diff + y_diff * y_diff;

            // Skip computation if the particle is outside the support radius.
            if(dist_sq > 4 * Particles[i].h * Particles[i].h) continue;

            // Compute kernel weight and volume product.
            double WV = W(dist_sq, Particles[i].h) * Particles[Neighbour_idx].mass / Particles[Neighbour_idx].density;

            // Compute renormalised MLS kernel.
            double MLS_Weight = (Particles[i].Beta[0] + Particles[i].Beta[1] * x_diff + Particles[i].Beta[2] * y_diff) * WV;
  
            // Update stress components.
            sigma_11 += Particles[Neighbour_idx].sigma[0] * MLS_Weight;
            sigma_12 += Particles[Neighbour_idx].sigma[1] * MLS_Weight;
            sigma_21 += Particles[Neighbour_idx].sigma[2] * MLS_Weight;
            sigma_22 += Particles[Neighbour_idx].sigma[3] * MLS_Weight;

            // Update gravitational effects component.
            g_stress += Particles[Neighbour_idx].density * y_diff * MLS_Weight;
        }

        // Compute off-diagonal average to enforce tensor symmetry.
        double avg_off_diag_stress = 0.5 * (sigma_12 + sigma_21);
        
        // Update boundary particle stress.
        Particles[i].sigma[0] = (sigma_11 + g * g_stress * sin(Slope));
        Particles[i].sigma[1] = avg_off_diag_stress;
        Particles[i].sigma[2] = avg_off_diag_stress;
        Particles[i].sigma[3] = (sigma_22 + g * g_stress * cos(Slope));
    }
}
void Compute_Temp_Boundary_Stress(std::vector<Particle>& Particles, const int Boundary_particles, const double Slope)
{   
    // Gravitational constant.
    double g = 9.80665;  

    #pragma omp parallel for
    for(int i = 0; i < Boundary_particles; i++)
    {
        // Initialise stress and gravitational effects.
        double sigma_11 = 0, sigma_12 = 0, sigma_21 = 0, sigma_22 = 0, g_stress = 0;

        for(int j = 0; j < Particles[i].Temp_QueryIDs.size(); j++)
        {
            int Neighbour_idx = Particles[i].Temp_QueryIDs[j];

            // Skip extrapolating stress from other boundary particles.
            if(Neighbour_idx < Boundary_particles) continue;

            // Compute relative position components.
            double x_diff = Particles[i].temp_position[0] - Particles[Neighbour_idx].temp_position[0];
            double y_diff = Particles[i].temp_position[1] - Particles[Neighbour_idx].temp_position[1];

            // Compute inter-particle distance squared.
            double dist_sq = x_diff * x_diff + y_diff * y_diff;

            // Skip computation if the particle is outside the support radius.
            if(dist_sq > 4 * Particles[i].h * Particles[i].h) continue;

            // Compute kernel weight and volume product.
            double WV = W(dist_sq, Particles[i].h) * Particles[Neighbour_idx].mass / Particles[Neighbour_idx].temp_density;

            // Compute renormalised MLS kernel.
            double MLS_Weight = (Particles[i].Beta[0] + Particles[i].Beta[1] * x_diff + Particles[i].Beta[2] * y_diff) * WV;
  
            // Update stress components.
            sigma_11 += Particles[Neighbour_idx].sigma[0] * MLS_Weight;
            sigma_12 += Particles[Neighbour_idx].sigma[1] * MLS_Weight;
            sigma_21 += Particles[Neighbour_idx].sigma[2] * MLS_Weight;
            sigma_22 += Particles[Neighbour_idx].sigma[3] * MLS_Weight;

            // Update gravitational effects component.
            g_stress += Particles[Neighbour_idx].temp_density * y_diff * MLS_Weight;
        }

        // Compute off-diagonal average to enforce tensor symmetry.
        double avg_off_diag_stress = 0.5 * (sigma_12 + sigma_21);
        
        // Update boundary particle stress.
        Particles[i].sigma[0] = (sigma_11 + g * g_stress * sin(Slope));
        Particles[i].sigma[1] = avg_off_diag_stress;
        Particles[i].sigma[2] = avg_off_diag_stress;
        Particles[i].sigma[3] = (sigma_22 + g * g_stress * cos(Slope));
    }
}

// Stress - gradient multiplication for flat packed arrays sigma = [sigma_11, sigma_12, sigma_21, sigma_22].
inline void Stress_x_Gradient(const double sigma[4], const double GradW[2], double SxG[2])
{
    double SxG_x = sigma[0] * GradW[0] + sigma[1] * GradW[1];
    double SxG_y = sigma[2] * GradW[0] + sigma[3] * GradW[1];

    SxG[0] = SxG_x;
    SxG[1] = SxG_y;
}

// Regularise the stress using a C^1 consistent MLS method to reduce short length scale noise - use every 5 steps or so.
void Regularise_Stress_MLS(std::vector<Particle>& Particles, const int Boundary_Particles)
{
    // Compute the number of dynamic particles.
    int Dynamic_Particles = Particles.size() - Boundary_Particles;

    // Initialise temporary variables storage.
    std::vector<double> Stress_Components(4 * Dynamic_Particles, 0.0);

    #pragma omp parallel for
    for(int i = Boundary_Particles; i < Particles.size(); i++)
    {   
        // Initialise regularised stress components.
        double sigma_11 = 0, sigma_12 = 0, sigma_21 = 0, sigma_22 = 0;

        // Compute regularised stress components.
        for(int j = 0; j < Particles[i].QueryIDs.size(); j++)
        {
            int Neighbour_idx = Particles[i].QueryIDs[j];

            // Skip boundary neighbours.
            if(Neighbour_idx < Boundary_Particles) continue;

            // Compute relative position components.
            double x_diff = Particles[i].position[0] - Particles[Neighbour_idx].position[0];
            double y_diff = Particles[i].position[1] - Particles[Neighbour_idx].position[1]; 

            // Compute inter-particle distance squared.
            double dist_sq = x_diff * x_diff + y_diff * y_diff;

            // Skip computation if the particle is outside the support radius.
            if(dist_sq > 4 * Particles[i].h * Particles[i].h) continue;

            // Compute kernel weight and volume product.
            double WV = W(dist_sq, Particles[i].h) * Particles[Neighbour_idx].mass / Particles[Neighbour_idx].density;

            // Correct with MLS weight.
            double MLS_Weight = (Particles[i].Beta[0] + Particles[i].Beta[1] * x_diff + Particles[i].Beta[2] * y_diff) * WV;

            // Update regularised stress components.
            sigma_11 += Particles[Neighbour_idx].sigma[0] * MLS_Weight;
            sigma_12 += Particles[Neighbour_idx].sigma[1] * MLS_Weight;
            sigma_21 += Particles[Neighbour_idx].sigma[2] * MLS_Weight;
            sigma_22 += Particles[Neighbour_idx].sigma[3] * MLS_Weight;
        }

        // Update stress component storage array.
        int local_idx = i - Boundary_Particles;

        // Compute off-diagonal average to enforce tensor symmetry.
        double avg_off_diag_stress = 0.5 * (sigma_12 + sigma_21);

        Stress_Components[4 * local_idx + 0] = sigma_11;
        Stress_Components[4 * local_idx + 1] = avg_off_diag_stress;
        Stress_Components[4 * local_idx + 2] = avg_off_diag_stress;
        Stress_Components[4 * local_idx + 3] = sigma_22;
    }

    // Assign stored quantites.
    for(int k = Boundary_Particles; k < Particles.size(); k++)
    {
        int local_idx = k - Boundary_Particles;

        // Update stresses.
        Particles[k].sigma[0] = Stress_Components[4 * local_idx + 0];
        Particles[k].sigma[1] = Stress_Components[4 * local_idx + 1];
        Particles[k].sigma[2] = Stress_Components[4 * local_idx + 2];
        Particles[k].sigma[3] = Stress_Components[4 * local_idx + 3];
    }
}
void Regularise_Temp_Stress_MLS(std::vector<Particle>& Particles, const int Boundary_Particles)
{
    // Compute the number of dynamic particles.
    int Dynamic_Particles = Particles.size() - Boundary_Particles;

    // Initialise temporary variables storage.
    std::vector<double> Stress_Components(4 * Dynamic_Particles, 0.0);

    #pragma omp parallel for
    for(int i = Boundary_Particles; i < Particles.size(); i++)
    {   
        // Initialise regularised stress components.
        double sigma_11 = 0, sigma_12 = 0, sigma_21 = 0, sigma_22 = 0;

        // Compute regularised stress components.
        for(int j = 0; j < Particles[i].Temp_QueryIDs.size(); j++)
        {
            int Neighbour_idx = Particles[i].Temp_QueryIDs[j];

            // Skip boundary neighbours.
            if(Neighbour_idx < Boundary_Particles) continue;

            // Compute relative position components.
            double x_diff = Particles[i].temp_position[0] - Particles[Neighbour_idx].temp_position[0];
            double y_diff = Particles[i].temp_position[1] - Particles[Neighbour_idx].temp_position[1]; 

            // Compute inter-particle distance squared.
            double dist_sq = x_diff * x_diff + y_diff * y_diff;

            // Skip computation if the particle is outside the support radius.
            if(dist_sq > 4 * Particles[i].h * Particles[i].h) continue;

            // Compute kernel weight and volume product.
            double WV = W(dist_sq, Particles[i].h) * Particles[Neighbour_idx].mass / Particles[Neighbour_idx].temp_density;

            // Correct with MLS weight.
            double MLS_Weight = (Particles[i].Beta[0] + Particles[i].Beta[1] * x_diff + Particles[i].Beta[2] * y_diff) * WV;

            // Update regularised stress components.
            sigma_11 += Particles[Neighbour_idx].sigma[0] * MLS_Weight;
            sigma_12 += Particles[Neighbour_idx].sigma[1] * MLS_Weight;
            sigma_21 += Particles[Neighbour_idx].sigma[2] * MLS_Weight;
            sigma_22 += Particles[Neighbour_idx].sigma[3] * MLS_Weight;
        }

        // Update stress component storage array.
        int local_idx = i - Boundary_Particles;

        // Compute off-diagonal average to enforce tensor symmetry.
        double avg_off_diag_stress = 0.5 * (sigma_12 + sigma_21);

        Stress_Components[4 * local_idx + 0] = sigma_11;
        Stress_Components[4 * local_idx + 1] = avg_off_diag_stress;
        Stress_Components[4 * local_idx + 2] = avg_off_diag_stress;
        Stress_Components[4 * local_idx + 3] = sigma_22;
    }

    // Assign stored quantites.
    for(int k = Boundary_Particles; k < Particles.size(); k++)
    {
        int local_idx = k - Boundary_Particles;

        // Update stresses.
        Particles[k].sigma[0] = Stress_Components[4 * local_idx + 0];
        Particles[k].sigma[1] = Stress_Components[4 * local_idx + 1];
        Particles[k].sigma[2] = Stress_Components[4 * local_idx + 2];
        Particles[k].sigma[3] = Stress_Components[4 * local_idx + 3];
    }
}

// Regularise the (deviatoric) strain rates using a C^1 consistent MLS method to reduce short length scale noise - use every 5 steps or so.
void Regularise_Strain_Rate_MLS(std::vector<Particle>& Particles, const int Boundary_Particles)
{
    // Compute the number of dynamic particles.
    int Dynamic_Particles = Particles.size() - Boundary_Particles;

    // Initialise temporary variables storage.
    std::vector<double> Strain_Rate_Components(4 * Dynamic_Particles, 0.0);

    #pragma omp parallel for
    for(int i = Boundary_Particles; i < Particles.size(); i++)
    {   
        // Initialise regularised strain rate components.
        double S_11 = 0, S_12 = 0, S_21 = 0, S_22 = 0;

        // Compute regularised strain rate components.
        for(int j = 0; j < Particles[i].QueryIDs.size(); j++)
        {
            int Neighbour_idx = Particles[i].QueryIDs[j];

            // Skip boundary neighbours.
            if(Neighbour_idx < Boundary_Particles) continue;

            // Compute relative position components.
            double x_diff = Particles[i].position[0] - Particles[Neighbour_idx].position[0];
            double y_diff = Particles[i].position[1] - Particles[Neighbour_idx].position[1]; 

            // Compute inter-particle distance squared.
            double dist_sq = x_diff * x_diff + y_diff * y_diff;

            // Skip computation if the particle is outside the support radius.
            if(dist_sq > 4 * Particles[i].h * Particles[i].h) continue;

            // Compute kernel weight and volume product.
            double WV = W(dist_sq, Particles[i].h) * Particles[Neighbour_idx].mass / Particles[Neighbour_idx].density;

            // Correct with MLS weight.
            double MLS_Weight = (Particles[i].Beta[0] + Particles[i].Beta[1] * x_diff + Particles[i].Beta[2] * y_diff) * WV;

            // Update regularised strain rate components.
            S_11 += Particles[Neighbour_idx].S[0] * MLS_Weight;
            S_12 += Particles[Neighbour_idx].S[1] * MLS_Weight;
            S_21 += Particles[Neighbour_idx].S[2] * MLS_Weight;
            S_22 += Particles[Neighbour_idx].S[3] * MLS_Weight;
        }

        // Update strain rate component storage array.
        int local_idx = i - Boundary_Particles;

        // Compute off-diagonal average to enforce tensor symmetry.
        double avg_off_diag_strain_rate = 0.5 * (S_12 + S_21);

        // Ensure the deviatoric strain is trace-free.
        double trace = (S_11 + S_22) / 2.0;

        Strain_Rate_Components[4 * local_idx + 0] = S_11 - trace;
        Strain_Rate_Components[4 * local_idx + 1] = avg_off_diag_strain_rate;
        Strain_Rate_Components[4 * local_idx + 2] = avg_off_diag_strain_rate;
        Strain_Rate_Components[4 * local_idx + 3] = S_22 - trace;
    }

    // Assign stored quantites.
    for(int k = Boundary_Particles; k < Particles.size(); k++)
    {
        int local_idx = k - Boundary_Particles;

        // Update strain rates.
        Particles[k].S[0] = Strain_Rate_Components[4 * local_idx + 0];
        Particles[k].S[1] = Strain_Rate_Components[4 * local_idx + 1];
        Particles[k].S[2] = Strain_Rate_Components[4 * local_idx + 2];
        Particles[k].S[3] = Strain_Rate_Components[4 * local_idx + 3];
    }
}
void Regularise_Temp_Strain_Rate_MLS(std::vector<Particle>& Particles, const int Boundary_Particles)
{
    // Compute the number of dynamic particles.
    int Dynamic_Particles = Particles.size() - Boundary_Particles;

    // Initialise temporary variables storage.
    std::vector<double> Strain_Rate_Components(4 * Dynamic_Particles, 0.0);

    #pragma omp parallel for
    for(int i = Boundary_Particles; i < Particles.size(); i++)
    {   
        // Initialise regularised strain rate components.
        double S_11 = 0, S_12 = 0, S_21 = 0, S_22 = 0;

        // Compute regularised strain rate components.
        for(int j = 0; j < Particles[i].Temp_QueryIDs.size(); j++)
        {
            int Neighbour_idx = Particles[i].Temp_QueryIDs[j];

            // Skip boundary neighbours.
            if(Neighbour_idx < Boundary_Particles) continue;

            // Compute relative position components.
            double x_diff = Particles[i].temp_position[0] - Particles[Neighbour_idx].temp_position[0];
            double y_diff = Particles[i].temp_position[1] - Particles[Neighbour_idx].temp_position[1]; 

            // Compute inter-particle distance squared.
            double dist_sq = x_diff * x_diff + y_diff * y_diff;

            // Skip computation if the particle is outside the support radius.
            if(dist_sq > 4 * Particles[i].h * Particles[i].h) continue;

            // Compute kernel weight and volume product.
            double WV = W(dist_sq, Particles[i].h) * Particles[Neighbour_idx].mass / Particles[Neighbour_idx].temp_density;

            // Correct with MLS weight.
            double MLS_Weight = (Particles[i].Beta[0] + Particles[i].Beta[1] * x_diff + Particles[i].Beta[2] * y_diff) * WV;

            // Update regularised strain rate components.
            S_11 += Particles[Neighbour_idx].S[0] * MLS_Weight;
            S_12 += Particles[Neighbour_idx].S[1] * MLS_Weight;
            S_21 += Particles[Neighbour_idx].S[2] * MLS_Weight;
            S_22 += Particles[Neighbour_idx].S[3] * MLS_Weight;
        }

        // Update strain rate component storage array.
        int local_idx = i - Boundary_Particles;

        // Compute off-diagonal average to enforce tensor symmetry.
        double avg_off_diag_strain_rate = 0.5 * (S_12 + S_21);

        // Ensure the deviatoric strain is trace-free.
        double trace = (S_11 + S_22) / 2.0;

        Strain_Rate_Components[4 * local_idx + 0] = S_11 - trace;
        Strain_Rate_Components[4 * local_idx + 1] = avg_off_diag_strain_rate;
        Strain_Rate_Components[4 * local_idx + 2] = avg_off_diag_strain_rate;
        Strain_Rate_Components[4 * local_idx + 3] = S_22 - trace;
    }

    // Assign stored quantites.
    for(int k = Boundary_Particles; k < Particles.size(); k++)
    {
        int local_idx = k - Boundary_Particles;

        // Update strain rates.
        Particles[k].S[0] = Strain_Rate_Components[4 * local_idx + 0];
        Particles[k].S[1] = Strain_Rate_Components[4 * local_idx + 1];
        Particles[k].S[2] = Strain_Rate_Components[4 * local_idx + 2];
        Particles[k].S[3] = Strain_Rate_Components[4 * local_idx + 3];
    }
}

// Return the velocity magnitude.
inline double Compute_Speed(double v[2])
{
    return sqrt(v[0] * v[0] + v[1] * v[1]);
}


// ==================== Physics Updates ====================

// Compute interpolated wall velocities (to enforce no-slip) and densities.
void Compute_Wall_Velocity_and_Density(std::vector<Particle>& Particles, const int Boundary_Particles, const double Min_Density, const double Max_Density)
{
    #pragma omp parallel for
    for(int i = 0; i < Boundary_Particles; i++)
    {   
        // Initialise velocity components and density.
        double vx = 0, vy = 0, density = 0;

        for(int j = 0; j < Particles[i].QueryIDs.size(); j++)
        {
            int Neighbour_idx = Particles[i].QueryIDs[j];

            // Skip extrapolating velocity from other boundary particles.
            if(Neighbour_idx < Boundary_Particles) continue;

            // Compute relative position components.
            double x_diff = Particles[i].position[0] - Particles[Neighbour_idx].position[0];
            double y_diff = Particles[i].position[1] - Particles[Neighbour_idx].position[1];

            // Compute inter-particle distance squared.
            double dist_sq = x_diff * x_diff + y_diff * y_diff;

            // Skip computation if the particle is outside the support radius.
            if(dist_sq > 4 * Particles[i].h * Particles[i].h) continue;

            // Compute kernel weight and volume product.
            double WV = W(dist_sq, Particles[i].h) * Particles[Neighbour_idx].mass / Particles[Neighbour_idx].density;

            // Compute renormalised MLS kernel.
            double MLS_Weight = (Particles[i].Beta[0] + Particles[i].Beta[1] * x_diff + Particles[i].Beta[2] * y_diff) * WV;

            // Compute velocity components.
            vx += Particles[Neighbour_idx].velocity[0] * MLS_Weight;
            vy += Particles[Neighbour_idx].velocity[1] * MLS_Weight;

            // Update density.
            density += Particles[Neighbour_idx].density * MLS_Weight;
        }

        // Enforce no-slip by opposing the average flow velocity at the wall.
        Particles[i].velocity[0] = -vx;
        Particles[i].velocity[1] = -vy;

        // Update wall density.
        if(density > Max_Density)
        {
            Particles[i].density = Max_Density;
        }
        else if(density < Min_Density)
        {
            Particles[i].density = Min_Density;
        }
        else
        {
            Particles[i].density = density;
        }
    }
}
void Compute_Temp_Wall_Velocity_and_Density(std::vector<Particle>& Particles, const int Boundary_Particles, const double Min_Density, const double Max_Density)
{
    #pragma omp parallel for
    for(int i = 0; i < Boundary_Particles; i++)
    {   
        // Initialise velocity components and density.
        double vx = 0, vy = 0, density = 0;

        for(int j = 0; j < Particles[i].Temp_QueryIDs.size(); j++)
        {
            int Neighbour_idx = Particles[i].Temp_QueryIDs[j];

            // Skip extrapolating velocity from other boundary particles.
            if(Neighbour_idx < Boundary_Particles) continue;

            // Compute relative position components.
            double x_diff = Particles[i].temp_position[0] - Particles[Neighbour_idx].temp_position[0];
            double y_diff = Particles[i].temp_position[1] - Particles[Neighbour_idx].temp_position[1];

            // Compute inter-particle distance squared.
            double dist_sq = x_diff * x_diff + y_diff * y_diff;

            // Skip computation if the particle is outside the support radius.
            if(dist_sq > 4 * Particles[i].h * Particles[i].h) continue;

            // Compute kernel weight and volume product.
            double WV = W(dist_sq, Particles[i].h) * Particles[Neighbour_idx].mass / Particles[Neighbour_idx].temp_density;

            // Compute renormalised MLS kernel.
            double MLS_Weight = (Particles[i].Beta[0] + Particles[i].Beta[1] * x_diff + Particles[i].Beta[2] * y_diff) * WV;

            // Compute velocity components.
            vx += Particles[Neighbour_idx].temp_velocity[0] * MLS_Weight;
            vy += Particles[Neighbour_idx].temp_velocity[1] * MLS_Weight;

            // Update density.
            density += Particles[Neighbour_idx].temp_density * MLS_Weight;
        }

        // Enforce no-slip by opposing the average flow velocity at the wall.
        Particles[i].temp_velocity[0] = -vx;
        Particles[i].temp_velocity[1] = -vy;

        // Update wall density.
        if(density > Max_Density)
        {
            Particles[i].temp_density = Max_Density;
        }
        else if(density < Min_Density)
        {
            Particles[i].temp_density = Min_Density;
        }
        else
        {
            Particles[i].temp_density = density;
        }
    }
}

// Compute the local sound speed for all particles.
void Compute_Sound_Speeds(std::vector<Particle>& Particles, const int Boundary_Particles)
{
    // Initialise material sound speed parameters.
    double E_min = 1e7; // Young's modulus of loose sand.
    double E_max = 8e7; // Young's modulus of dense sand.

    #pragma omp parallel for
    for(int i = 0; i < Particles.size(); i++)
    {
        // Initialise and compute local sound speed parameters.
        double phi_max = Particles[i].phi_c; // Maximum packing fraction.
        double phi_min = Particles[i].phi_min; // Minimum packing fraction.
        double phi = Particles[i].phi(); // Current packing fraction.
        double E = E_min + (phi - phi_min) / (phi_max - phi_min) * (E_max - E_min); // Linearly interpolated Young's modulus.
        Particles[i].C = sqrt(E / Particles[i].density); // Sound speed.
    }
}
void Compute_Temp_Sound_Speeds(std::vector<Particle>& Particles, const int Boundary_Particles)
{
    // Initialise material sound speed parameters.
    double E_min = 1e7; // Young's modulus of loose sand.
    double E_max = 8e7; // Young's modulus of dense sand.

    #pragma omp parallel for
    for(int i = 0; i < Particles.size(); i++)
    {
        // Initialise and compute local sound speed parameters.
        double phi_max = Particles[i].phi_c; // Maximum packing fraction.
        double phi_min = Particles[i].phi_min; // Minimum packing fraction.
        double phi = Particles[i].temp_phi(); // Current packing fraction.
        double E = E_min + (phi - phi_min) / (phi_max - phi_min) * (E_max - E_min); // Linearly interpolated Young's modulus.
        Particles[i].C = sqrt(E / Particles[i].temp_density); // Sound speed.
    }
}

// Predict velocity, position, and density. Use viscosity type = 1 for Monaghan artificial viscosity (suitable for general flows) alone, and = 2 for Bui viscous damping (suitable for static collapses) too.
void Predict_Velocity_Position_and_Density(std::vector<Particle>& Particles, const int Boundary_Particles, const double dt, const double Slope, const double Min_Density, const double Max_Density, const int viscosity_type)
{
    // Gravitational constant.
    double g = 9.80665; 

    // Compute velocity, position, and density.
    #pragma omp parallel for 
    for(int i = Boundary_Particles; i < Particles.size(); i++)
    {
        // Initialise force components.
        double F_1 = 0, F_2 = 0;

        // Initialise density diffusion term.
        double diffusion = 0;

        for(int j = 0; j < Particles[i].QueryIDs.size(); j++)
        {   
            // -------------------
            // KERNEL GRADIENT CALCULATIONS
            // -------------------

            int Neighbour_idx = Particles[i].QueryIDs[j];

            // Compute relative position components.
            double x_diff = Particles[i].position[0] - Particles[Neighbour_idx].position[0];
            double y_diff = Particles[i].position[1] - Particles[Neighbour_idx].position[1];

            // Compute inter-particle distance squared.
            double dist_sq = x_diff * x_diff + y_diff * y_diff;

            // Skip computation if the particle is outside the support radius.
            if(dist_sq > 4 * Particles[i].h * Particles[i].h) continue;

            // Initialise, compute, and renormalise the kernel gradient.
            double gradW[2] = {0, 0};
            GradW(x_diff, y_diff, dist_sq, Particles[i].h, gradW);
            Normalise_Grad(Particles[i].L, gradW);

            // -------------------
            // SPH PARAMETERS
            // -------------------

            // Cache the smoothing length, densities, and mass.
            double h = Particles[i].h;
            double rho_i = Particles[i].density;
            double rho_j = Particles[Neighbour_idx].density;
            double m = Particles[Neighbour_idx].mass;

            // Compute neighbour volume.
            double volume = m / rho_j;

            // -------------------
            // VELOCITY CALCULATIONS
            // -------------------

            // Compute relative velocity components.
            double vx_diff = Particles[i].velocity[0] - Particles[Neighbour_idx].velocity[0];
            double vy_diff = Particles[i].velocity[1] - Particles[Neighbour_idx].velocity[1];

            // Initialise Monaghan artificial viscosity.
            double AV = 0; 

            // Compute artificial viscosity coefficients.
            if(viscosity_type == 1 || viscosity_type == 2)
            {
                // Compute the dot product of the relative position and velocity.
                double dot = x_diff * vx_diff + y_diff * vy_diff;

                // If the pairwise particle divergence is non-positive, apply viscosity.
                if(dot <= 0)
                {
                    // Artificial viscosity parameters.
                    double alpha = 0.1;
                    double mu = h * dot / (dist_sq + 0.01 * h * h);
                    double avg_density = 0.5 * (rho_i + rho_j);
                    double avg_C = 0.5 * (Particles[i].C + Particles[Neighbour_idx].C);

                    AV = (alpha * avg_C * mu) / avg_density;
                } 
            }

            // Initialise and compute the stess-gradient products.
            double SxG_i[2] = {0, 0};
            double SxG_j[2] = {0, 0};
            Stress_x_Gradient(Particles[i].sigma, gradW, SxG_i);
            Stress_x_Gradient(Particles[Neighbour_idx].sigma, gradW, SxG_j);

            // Update force components.
            F_1 += m * ((SxG_i[0] + SxG_j[0]) / (rho_i * rho_j) + AV * gradW[0]);
            F_2 += m * ((SxG_i[1] + SxG_j[1]) / (rho_i * rho_j) + AV * gradW[1]);

            // -------------------
            // DENSITY CALCULATIONS
            // -------------------

            // Initialise delta-SPH psi component.
            double psi = 0;

            // Compute backward density difference.
            double density_diff = rho_j - rho_i;

            // Compute density gradient component sums.
            double rho_sum_x = Particles[Neighbour_idx].Density_Grad[0] + Particles[i].Density_Grad[0];
            double rho_sum_y = Particles[Neighbour_idx].Density_Grad[1] + Particles[i].Density_Grad[1];

            // Compute density gradient sum and backwards relative position dot product.
            double rho_dot = rho_sum_x * -x_diff + rho_sum_y * -y_diff;

            // Update psi components.
            psi = density_diff - 0.5 * rho_dot;

            // Compute backward relative position and kernel gradient 
            double grad_dot = gradW[0] * -x_diff + gradW[1] * -y_diff;

            // Update diffusion value.
            diffusion += psi * (grad_dot / dist_sq) * volume;
        }

        // Initialise Bui viscous damping.
        double VD = 0;

        // Compute viscous damping coefficient.
        if(viscosity_type == 2)
        {
            // Damping scale.
            double xi = 5e-5;
            VD = xi / Particles[i].h * Particles[i].C;
        }

        // Update acceleration vector.
        Particles[i].temp_acceleration[0] = (F_1 - g * sin(Slope)) / Particles[i].mass;
        Particles[i].temp_acceleration[1] = (F_2 - g * cos(Slope)) / Particles[i].mass;

        // Update predicted velocity.
        Particles[i].temp_velocity[0] = Particles[i].velocity[0] + (F_1 - g * sin(Slope) - VD * Particles[i].velocity[0]) * (dt / 2.0);
        Particles[i].temp_velocity[1] = Particles[i].velocity[1] + (F_2 - g * cos(Slope) - VD * Particles[i].velocity[1]) * (dt / 2.0);

        // Update predicted position.
        Particles[i].temp_position[0] = Particles[i].position[0] + Particles[i].velocity[0] * (dt / 2.0);
        Particles[i].temp_position[1] = Particles[i].position[1] + Particles[i].velocity[1] * (dt / 2.0);

        // Diffusion parameter.
        double delta = 0.025;

        // Compute predicted density at half time step.
        double density = Particles[i].density - (Particles[i].density * Particles[i].div_v - 2 * delta * Particles[i].h * Particles[i].C * diffusion) * (dt / 2.0);

        if(density > Max_Density)
        {
            Particles[i].temp_density = Max_Density;
        }
        else if(density < Min_Density)
        {
            Particles[i].temp_density = Min_Density;
        }
        else
        {
            Particles[i].temp_density = density;
        }
    }
}
void Correct_Velocity_Position_and_Density(std::vector<Particle>& Particles, const int Boundary_Particles, const double dt, const double Slope, const double Min_Density, const double Max_Density, const int viscosity_type)
{
    // Gravitational constant.
    double g = 9.80665; 

    // Compute velocity, position, and density.
    #pragma omp parallel for 
    for(int i = Boundary_Particles; i < Particles.size(); i++)
    {
        // Initialise force components.
        double F_1 = 0, F_2 = 0;

        // Initialise density diffusion term.
        double diffusion = 0;

        for(int j = 0; j < Particles[i].Temp_QueryIDs.size(); j++)
        {   
            // -------------------
            // KERNEL GRADIENT CALCULATIONS
            // -------------------

            int Neighbour_idx = Particles[i].Temp_QueryIDs[j];

            // Compute relative position components.
            double x_diff = Particles[i].temp_position[0] - Particles[Neighbour_idx].temp_position[0];
            double y_diff = Particles[i].temp_position[1] - Particles[Neighbour_idx].temp_position[1];

            // Compute inter-particle distance squared.
            double dist_sq = x_diff * x_diff + y_diff * y_diff;

            // Skip computation if the particle is outside the support radius.
            if(dist_sq > 4 * Particles[i].h * Particles[i].h) continue;

            // Initialise, compute, and renormalise the kernel gradient.
            double gradW[2] = {0, 0};
            GradW(x_diff, y_diff, dist_sq, Particles[i].h, gradW);
            Normalise_Grad(Particles[i].L, gradW);

            // -------------------
            // SPH PARAMETERS
            // -------------------

            // Cache the smoothing length, densities, and mass.
            double h = Particles[i].h;
            double rho_i = Particles[i].temp_density;
            double rho_j = Particles[Neighbour_idx].temp_density;
            double m = Particles[Neighbour_idx].mass;

            // Compute neighbour volume.
            double volume = m / rho_j;

            // -------------------
            // VELOCITY CALCULATIONS
            // -------------------

            // Compute relative velocity components.
            double vx_diff = Particles[i].temp_velocity[0] - Particles[Neighbour_idx].temp_velocity[0];
            double vy_diff = Particles[i].temp_velocity[1] - Particles[Neighbour_idx].temp_velocity[1];

            // Initialise Monaghan artificial viscosity.
            double AV = 0; 

            // Compute artificial viscosity coefficients.
            if(viscosity_type == 1 || viscosity_type == 2)
            {
                // Compute the dot product of the relative position and velocity.
                double dot = x_diff * vx_diff + y_diff * vy_diff;

                // If the pairwise particle divergence is non-positive, apply viscosity.
                if(dot <= 0)
                {
                    // Artificial viscosity parameters.
                    double alpha = 0.1;
                    double mu = h * dot / (dist_sq + 0.01 * h * h);
                    double avg_density = 0.5 * (rho_i + rho_j);
                    double avg_C = 0.5 * (Particles[i].C + Particles[Neighbour_idx].C);

                    AV = (alpha * avg_C * mu) / avg_density;
                } 
            }

            // Initialise and compute the stess-gradient products.
            double SxG_i[2] = {0, 0};
            double SxG_j[2] = {0, 0};
            Stress_x_Gradient(Particles[i].sigma, gradW, SxG_i);
            Stress_x_Gradient(Particles[Neighbour_idx].sigma, gradW, SxG_j);

            // Update force components.
            F_1 += m * ((SxG_i[0] + SxG_j[0]) / (rho_i * rho_j) + AV * gradW[0]);
            F_2 += m * ((SxG_i[1] + SxG_j[1]) / (rho_i * rho_j) + AV * gradW[1]);

            // -------------------
            // DENSITY CALCULATIONS
            // -------------------

            // Initialise delta-SPH psi component.
            double psi = 0;

            // Compute backward density difference.
            double density_diff = rho_j - rho_i;

            // Compute density gradient component sums.
            double rho_sum_x = Particles[Neighbour_idx].Density_Grad[0] + Particles[i].Density_Grad[0];
            double rho_sum_y = Particles[Neighbour_idx].Density_Grad[1] + Particles[i].Density_Grad[1];

            // Compute density gradient sum and backwards relative position dot product.
            double rho_dot = rho_sum_x * -x_diff + rho_sum_y * -y_diff;

            // Update psi components.
            psi = density_diff - 0.5 * rho_dot;

            // Compute backward relative position and kernel gradient 
            double grad_dot = gradW[0] * -x_diff + gradW[1] * -y_diff;

            // Update diffusion value.
            diffusion += psi * (grad_dot / dist_sq) * volume;
        }

        // Initialise Bui viscous damping.
        double VD = 0;

        // Compute viscous damping coefficient.
        if(viscosity_type == 2)
        {
            // Damping scale.
            double xi = 5e-5;
            VD = xi / Particles[i].h * Particles[i].C;
        }

        // Update acceleration vector.
        Particles[i].acceleration[0] = (F_1 - g * sin(Slope)) / Particles[i].mass;
        Particles[i].acceleration[1] = (F_2 - g * cos(Slope)) / Particles[i].mass;

        // Update velocity.
        Particles[i].velocity[0] = Particles[i].velocity[0] + (F_1 - g * sin(Slope) - VD * Particles[i].temp_velocity[0]) * dt;
        Particles[i].velocity[1] = Particles[i].velocity[1] + (F_2 - g * cos(Slope) - VD * Particles[i].temp_velocity[1]) * dt;

        // Update position.
        Particles[i].position[0] = Particles[i].position[0] + Particles[i].temp_velocity[0] * dt;
        Particles[i].position[1] = Particles[i].position[1] + Particles[i].temp_velocity[1] * dt;

        // Diffusion parameter.
        double delta = 0.025;

        // Compute predicted density at half time step.
        double density = Particles[i].density - (Particles[i].temp_density * Particles[i].div_v - 2 * delta * Particles[i].h * Particles[i].C * diffusion) * dt;

        if(density > Max_Density)
        {
            Particles[i].density = Max_Density;
        }
        else if(density < Min_Density)
        {
            Particles[i].density = Min_Density;
        }
        else
        {
            Particles[i].density = density;
        }
    }
}

// Compute step sizes using CFL condition and post-map update displacement magnitude.
double Compute_Predictor_dt_and_Map_Update_Displacement(std::vector<Particle>& Particles, const int Boundary_Particles, const double Smoothing_Length, const double c0, double& delta)
{
    // Initialise max speed, acceleration, and displacement variables.
    double v_max = 0, a_max = 0, disp_max = 0;

    for(int i = Boundary_Particles; i < Particles.size(); i++)
    {
        // Compute local velocity, acceleration, and post-map update displacement magnitude squared.
        double a_mag = Particles[i].acceleration[0] * Particles[i].acceleration[0] + Particles[i].acceleration[1] * Particles[i].acceleration[1];
        double v_mag = Particles[i].velocity[0] * Particles[i].velocity[0] + Particles[i].velocity[1] * Particles[i].velocity[1];
        double dx = Particles[i].position[0] - Particles[i].map_pos[0];
        double dy = Particles[i].position[1] - Particles[i].map_pos[1];
        double disp_mag = dx * dx + dy * dy;

        // Update maxima if current values are larger.
        if(v_max < v_mag)
        {
            v_max = v_mag;
        }

        if(a_max < a_mag)
        {
            a_max = a_mag;
        }

        if(disp_max < disp_mag)
        {
            disp_max = disp_mag;
        }
    }

    // Compute actual magnitude.
    a_max = sqrt(a_max);
    v_max = sqrt(v_max);

    // Update post-map-update displacement.
    delta = disp_max;

    // Find minimum necessary time-step.
    double dt_1 = Smoothing_Length / c0;
    double dt_2 = std::sqrt(Smoothing_Length / (a_max + 1e-12));
    double dt_3 = Smoothing_Length / (10.0 * v_max + 1e-12);

    double min_dt = dt_1;

    if (dt_2 < min_dt) min_dt = dt_2;
    if (dt_3 < min_dt) min_dt = dt_3;

    // Return valid timestep.
    return 0.1 * min_dt;
}
double Compute_Corrector_dt_and_Map_Update_Displacement(std::vector<Particle>& Particles, const int Boundary_Particles, const double Smoothing_Length, const double c0, double& temp_delta)
{
    // Initialise max speed, acceleration, and displacement variables.
    double v_max = 0, a_max = 0, disp_max = 0;

    for(int i = Boundary_Particles; i < Particles.size(); i++)
    {
        // Compute local velocity, acceleration, and post-map update displacement magnitude squared.
        double a_mag = Particles[i].temp_acceleration[0] * Particles[i].temp_acceleration[0] + Particles[i].temp_acceleration[1] * Particles[i].temp_acceleration[1];
        double v_mag = Particles[i].temp_velocity[0] * Particles[i].temp_velocity[0] + Particles[i].temp_velocity[1] * Particles[i].temp_velocity[1];
        double dx = Particles[i].temp_position[0] - Particles[i].temp_map_pos[0];
        double dy = Particles[i].temp_position[1] - Particles[i].temp_map_pos[1];
        double disp_mag = dx * dx + dy * dy;

        // Update maxima if current values are larger.
        if(v_max < v_mag)
        {
            v_max = v_mag;
        }

        if(a_max < a_mag)
        {
            a_max = a_mag;
        }

        if(disp_max < disp_mag)
        {
            disp_max = disp_mag;
        }
    }

    // Compute actual magnitude.
    a_max = sqrt(a_max);
    v_max = sqrt(v_max);

    // Update post-map-update displacement.
    temp_delta = disp_max;

    // Find minimum necessary time-step.
    double dt_1 = Smoothing_Length / c0;
    double dt_2 = std::sqrt(Smoothing_Length / (a_max + 1e-12));
    double dt_3 = Smoothing_Length / (10.0 * v_max + 1e-12);

    double min_dt = dt_1;

    if (dt_2 < min_dt) min_dt = dt_2;
    if (dt_3 < min_dt) min_dt = dt_3;

    // Return valid timestep.
    return 0.1 * min_dt;
}

double Compute_Map_Update_Displacement(std::vector<Particle>& Particles, const int Boundary_Particles)
{
    // Initialise max displacement variable.
    double disp_max = 0;

    for(int i = Boundary_Particles; i < Particles.size(); i++)
    {
        // Compute post-map update displacement magnitude squared.
        double dx = Particles[i].position[0] - Particles[i].map_pos[0];
        double dy = Particles[i].position[1] - Particles[i].map_pos[1];
        double disp_mag = dx * dx + dy * dy;

        // Update maxima if current values are larger.
        if(disp_max < disp_mag)
        {
            disp_max = disp_mag;
        }
    }

    return disp_max;
}


// ==================== Particle Shifting ====================

// Compute the flat-packed gradient renormalisation matrix in format: [L_11, L_12, L_21, L_22] for use in the post-shift correction step.
void Compute_L_matrices(std::vector<Particle>& Particles, const int Boundary_Particles)
{
    #pragma omp parallel for
    for(int i = Boundary_Particles; i < Particles.size(); i++)
    {
        // Initialise L (inverse) matrix components.
        double L_inv_11 = 0, L_inv_12 = 0, L_inv_21 = 0, L_inv_22 = 0;

        // Compute L matrix components.
        for(int j = 0; j < Particles[i].QueryIDs.size(); j++)
        {   
            int Neighbour_idx = Particles[i].QueryIDs[j];

            double x_diff = Particles[i].position[0] - Particles[Neighbour_idx].position[0];
            double y_diff = Particles[i].position[1] - Particles[Neighbour_idx].position[1];

            // Compute inter-particle distance squared.
            double dist_sq = x_diff * x_diff + y_diff * y_diff;

            // Skip computation if the particle is outside the support radius.
            if(dist_sq > 4 * Particles[i].h * Particles[i].h) continue;
            
            // Initialise and compute the gradient.
            double gradW[2] = {0, 0};
            GradW(x_diff, y_diff, dist_sq, Particles[i].h, gradW);

            // Compute normalisation matrix elements.
            double volume = Particles[Neighbour_idx].mass / Particles[Neighbour_idx].density;

            L_inv_11 += -x_diff * gradW[0] * volume;
            L_inv_12 += -x_diff * gradW[1] * volume;
            L_inv_21 += -y_diff * gradW[0] * volume;
            L_inv_22 += -y_diff * gradW[1] * volume;
        }

        // Compute determinant of the L (inverse) matrix.
        double det_L_inv = L_inv_11 * L_inv_22 - L_inv_12 * L_inv_21;

        if(fabs(det_L_inv) < 1e-12)
        {   
            // If the matrix is singular, return the identity.
            Particles[i].L[0] = 1.0;
            Particles[i].L[1] = 0.0;
            Particles[i].L[2] = 0.0;
            Particles[i].L[3] = 1.0;
        }
        else
        {
            // Compute the reciprocal of the determinant.
            double det_L_inv_reciprocal = 1.0 / det_L_inv;

            // Return L in flat-packed form.
            Particles[i].L[0] = det_L_inv_reciprocal *  L_inv_22;
            Particles[i].L[1] = det_L_inv_reciprocal * -L_inv_12;
            Particles[i].L[2] = det_L_inv_reciprocal * -L_inv_21;
            Particles[i].L[3] = det_L_inv_reciprocal *  L_inv_11;
        }
    }
}

// Sort particles into four classes based on their flow position: 1) free surface, 2) free-surface vicinity, 3) bulk-flow.
void Sort_Particles(std::vector<Particle>& Particles, const int Boundary_Particles)
{
    // Free-surface cut off.
    const double gamma = 1.5;

    // First pass: compute divergence and assign likely classes (free-surface or bulk-flow).
    #pragma omp parallel for
    for(int i = Boundary_Particles; i < Particles.size(); i++)
    {
        double pos_div = 0;

        for(int j = 0; j < Particles[i].QueryIDs.size(); j++)
        {
            int Neighbour_idx = Particles[i].QueryIDs[j];

            // Compute relative position components.
            double x_diff = Particles[i].position[0] - Particles[Neighbour_idx].position[0];
            double y_diff = Particles[i].position[1] - Particles[Neighbour_idx].position[1];

            // Compute inter-particle distance squared.
            double dist_sq = x_diff * x_diff + y_diff * y_diff;

            // Skip computation if the particle is outside the support radius.
            if(dist_sq > 4 * Particles[i].h * Particles[i].h) continue;

            // Initialise and compute the uncorrected kernel gradient.
            double gradW[2] = {0, 0};
            GradW(x_diff, y_diff, dist_sq, Particles[i].h, gradW);

            // Compute neighbour particle volume.
            double volume = Particles[Neighbour_idx].mass / Particles[Neighbour_idx].density;

            pos_div += (- x_diff * gradW[0] - y_diff * gradW[1]) * volume;
        }

        // Assign initial class (free-surface or bulk).
        if(pos_div < gamma)
        {
            Particles[i].type = 1; 
        }
        else if(pos_div <= 2.0)
        {
            Particles[i].type = 3; 
        }
    }

    // Second pass: identify free-surface vicinity particles.
    #pragma omp parallel for
    for(int i = 0; i < Particles.size(); i++)
    {
        // Filter candidates for vicinity class.
        if(Particles[i].type == 3) 
        {
            for(int j = 0; j < Particles[i].QueryIDs.size(); j++)
            {
                int Neighbour_idx = Particles[i].QueryIDs[j];

                if(Particles[Neighbour_idx].type == 1)
                {
                    // Compute relative position components.
                    double x_diff = Particles[i].position[0] - Particles[Neighbour_idx].position[0];
                    double y_diff = Particles[i].position[1] - Particles[Neighbour_idx].position[1];
                    double dist = sqrt(x_diff * x_diff + y_diff * y_diff);

                    if(dist <= Particles[i].h)
                    {
                        // If the particle has a free-surface neighbour, update its class.
                        Particles[i].type = 2; 
                        break;
                    }
                }
            }
        }
    }
}

// Shift the particle based on particle concentration gradients (Fick's law) using Wang's IPS.
void Shift_Particles(std::vector<Particle>& Particles, const int Boundary_Particles, const double Spacing, const double Smoothing_Length, const double dt)
{
    // Evaluate the kernel at the initial particle spacing.
    double initial_W = W(Spacing * Spacing, Smoothing_Length);

    // Evaluate the kernel at 0.
    double zero_W = W(0, Smoothing_Length);

    // Compute tensile instability term exponent.
    double n = zero_W / initial_W;

    #pragma omp parallel for
    for(int i = Boundary_Particles; i < Particles.size(); i++)
    {
        // Skip shifting free surface.
        if(Particles[i].type == 1) continue;

        // Free-surface vicinity particles.
        if(Particles[i].type == 2)
        {
            // Initialise concentration gradient.
            double grad_C[2] = {0, 0};

            // Cache the current smoothing length.
            double h = Particles[i].h;

            // Initialise local max speed and nearest free-surface squared distance.
            double v_max = Particles[i].velocity[0] * Particles[i].velocity[0] + Particles[i].velocity[1] * Particles[i].velocity[1];
            double min_dist = 4 * h * h; // Squared kernel support radius.

            // Loop through particles to find maximum speed and minimum distance.
            for(int j = 0; j < Particles[i].QueryIDs.size(); j++)
            {
                int Neighbour_idx = Particles[i].QueryIDs[j];

                // Compute current particle speed squared.
                double v_current = Particles[Neighbour_idx].velocity[0] * Particles[Neighbour_idx].velocity[0] + Particles[Neighbour_idx].velocity[1] * Particles[Neighbour_idx].velocity[1];

                // Check if the current speed is larger than the maximum.
                if(v_max < v_current)
                {
                    v_max = v_current;
                }

                // Compute particle distance if it is at the free-surface.
                if(Particles[Neighbour_idx].type == 1)
                {
                    // Compute relative position components.
                    double x_diff = Particles[i].position[0] - Particles[Neighbour_idx].position[0];
                    double y_diff = Particles[i].position[1] - Particles[Neighbour_idx].position[1];

                    // Compute distance.
                    double dist = x_diff * x_diff + y_diff * y_diff;

                    // Recompute minimum distance.
                    if(dist < min_dist)
                    {
                        min_dist = dist;
                    }
                }
            }

            // Use actual capped velocity magnitude.
            v_max = std::max(sqrt(v_max), 0.075);

            // Compute concentration gradient.
            for(int k = 0; k < Particles[i].QueryIDs.size(); k++)
            {
                int Neighbour_idx = Particles[i].QueryIDs[k];

                // Compute relative position components.
                double x_diff = Particles[i].position[0] - Particles[Neighbour_idx].position[0];
                double y_diff = Particles[i].position[1] - Particles[Neighbour_idx].position[1];

                // Compute squared distance.
                double dist_sq = x_diff * x_diff + y_diff * y_diff;

                // Skip if particle exceeds minimum free-surface distance.
                if(min_dist < dist_sq) continue;

                // Compute kernel weight.
                double Weight = W(dist_sq, h);

                // Compute tensile instability term.
                double f = 0.2 * pow(Weight / initial_W, n);

                // Initialise and compute the kernel gradient.
                double gradW[2] = {0, 0};
                GradW(x_diff, y_diff, dist_sq, Particles[i].h, gradW);

                // Compute neighbour particle volume.
                double volume = Particles[Neighbour_idx].mass / Particles[Neighbour_idx].density;

                // Update concentration gradient components.
                grad_C[0] += volume * f * gradW[0];
                grad_C[1] += volume * f * gradW[1];
            }

            // Compute particle shift vector components.
            double delta_r_x = -2 * h * dt * v_max * grad_C[0];
            double delta_r_y = -2 * h * dt * v_max * grad_C[1];

            // Store previous position.
            Particles[i].prev_position[0] = Particles[i].position[0];
            Particles[i].prev_position[1] = Particles[i].position[1];

            // Shift the current particle position.
            Particles[i].position[0] += delta_r_x;
            Particles[i].position[1] += delta_r_y;
        }



        // Shift bulk flow particles according to Fick's law.
        if(Particles[i].type == 3)
        {
            // Initialise concentration gradient.
            double grad_C[2] = {0, 0};

            // Cache the current smoothing length.
            double h = Particles[i].h;

            // Initialise local max speed
            double v_max = Particles[i].velocity[0] * Particles[i].velocity[0] + Particles[i].velocity[1] * Particles[i].velocity[1];

            // Loop through particles to find maximum speed and minimum distance.
            for(int j = 0; j < Particles[i].QueryIDs.size(); j++)
            {
                int Neighbour_idx = Particles[i].QueryIDs[j];

                // Compute current particle speed squared.
                double v_current = Particles[Neighbour_idx].velocity[0] * Particles[Neighbour_idx].velocity[0] + Particles[Neighbour_idx].velocity[1] * Particles[Neighbour_idx].velocity[1];

                // Check if the current speed is larger than the maximum.
                if(v_max < v_current)
                {
                    v_max = v_current;
                }
            }

            // Use actual capped velocity magnitude.
            v_max = std::max(sqrt(v_max), 0.075);

            // Compute concentration gradient.
            for(int k = 0; k < Particles[i].QueryIDs.size(); k++)
            {
                int Neighbour_idx = Particles[i].QueryIDs[k];

                // Compute relative position components.
                double x_diff = Particles[i].position[0] - Particles[Neighbour_idx].position[0];
                double y_diff = Particles[i].position[1] - Particles[Neighbour_idx].position[1];

                // Compute inter-particle distance squared.
                double dist_sq = x_diff * x_diff + y_diff * y_diff;

                // Skip computation if the particle is outside the support radius.
                if(dist_sq > 4 * Particles[i].h * Particles[i].h) continue;

                // Compute kernel weight.
                double Weight = W(dist_sq, h);

                // Compute tensile instability term.
                double f = 0.2 * pow(Weight / initial_W, n);

                // Initialise and compute the kernel gradient.
                double gradW[2] = {0, 0};
                GradW(x_diff, y_diff, dist_sq, Particles[i].h, gradW);

                // Compute neighbour particle volume.
                double volume = Particles[Neighbour_idx].mass / Particles[Neighbour_idx].density;

                // Update concentration gradient components.
                grad_C[0] += volume * (1 + f) * gradW[0];
                grad_C[1] += volume * (1 + f) * gradW[1];
            }

            // Compute particle shift vector components.
            double delta_r_x = -2 * h * dt * v_max * grad_C[0];
            double delta_r_y = -2 * h * dt * v_max * grad_C[1];

            // Store previous position.
            Particles[i].prev_position[0] = Particles[i].position[0];
            Particles[i].prev_position[1] = Particles[i].position[1];

            // Shift the current particle position.
            Particles[i].position[0] += delta_r_x;
            Particles[i].position[1] += delta_r_y;
        }
    }
}

// Correct shifted particles' velocity and density using a first order Taylor series.
void Correct_Shifted_Particle_Physics(std::vector<Particle>& Particles, const int Boundary_Particles)
{
    #pragma omp parallel for
    for(int i = Boundary_Particles; i < Particles.size(); i ++)
    {
        // Initialise velocity gradient tensor components.
        double dV_11 = 0, dV_12 = 0, dV_21 = 0, dV_22 = 0;

        // Initialise density gradient components.
        double DG_1 = 0, DG_2 = 0;

        if(Particles[i].type == 1) continue;

        for(int j = 0; j < Particles[i].QueryIDs.size(); j++)
        {
                int Neighbour_idx = Particles[i].QueryIDs[j];

                // -------------------
                // KERNEL GRADIENT CALCULATIONS
                // -------------------

                // Compute relative pre-shift position components.
                double x_diff = Particles[i].prev_position[0] - Particles[Neighbour_idx].prev_position[0]; // Use x_i - x_j for the position.
                double y_diff = Particles[i].prev_position[1] - Particles[Neighbour_idx].prev_position[1];

                // Compute inter-particle distance squared.
                double dist_sq = x_diff * x_diff + y_diff * y_diff;

                // Skip computation if the particle is outside the support radius.
                if(dist_sq > 4 * Particles[i].h * Particles[i].h) continue;
                    
                // Initialise, compute, and renormalise the kernel gradient.
                double gradW[2] = {0, 0};
                GradW(x_diff, y_diff, dist_sq, Particles[i].h, gradW);
                Normalise_Grad(Particles[i].L, gradW);

                // -------------------
                // SPH PARAMETERS
                // -------------------

                // Cache the densities and mass.
                double rho_i = Particles[i].density;
                double rho_j = Particles[Neighbour_idx].density;
                double m = Particles[Neighbour_idx].mass;

                // Compute neighbour volume.
                double volume = m / rho_j;

                // -------------------
                // VELOCITY GRADIENT TENSOR CALCULATIONS
                // -------------------

                double vx_diff = Particles[Neighbour_idx].velocity[0] - Particles[i].velocity[0]; // Use v_j - v_i for the velocity.
                double vy_diff = Particles[Neighbour_idx].velocity[1] - Particles[i].velocity[1];

                // Compute velocity gradient elements.
                dV_11 += vx_diff * gradW[0] * volume;
                dV_12 += vx_diff * gradW[1] * volume;
                dV_21 += vy_diff * gradW[0] * volume;
                dV_22 += vy_diff * gradW[1] * volume;

                // -------------------
                // DENSITY GRADIENT CALCULATIONS
                // -------------------

                // Compute neighbour density difference.
                double density_diff = rho_j - rho_i;

                // Update density gradient components.
                DG_1 += density_diff * gradW[0] * volume;
                DG_2 += density_diff * gradW[1] * volume;
        }

        // Compute shift-position component differences.
        double dx = Particles[i].position[0] - Particles[i].prev_position[0];
        double dy = Particles[i].position[1] - Particles[i].prev_position[1];

        // Update shifted particle density.
        Particles[i].density += DG_1 * dx + DG_2 * dy;

        // Update shifted particle velocity.
        Particles[i].velocity[0] += dV_11 * dx + dV_12 * dy;
        Particles[i].velocity[1] += dV_21 * dx + dV_22 * dy;
    }
}


// ==================== Debugging ====================

void Check_For_NaN_Inf(std::vector<Particle>& Particles) 
{
    for (int i = 0; i < (int)Particles.size(); i++) {
        auto& p = Particles[i];

        for (int d = 0; d < 2; d++) {
            if (std::isnan(p.position[d]) || std::isinf(p.position[d])) {
                throw std::runtime_error("NaN/Inf in position of particle " + std::to_string(i) +
                                         " dimension " + std::to_string(d) + ": " + std::to_string(p.position[d]));
            }
            if (std::isnan(p.temp_position[d]) || std::isinf(p.temp_position[d])) {
                throw std::runtime_error("NaN/Inf in temp_position of particle " + std::to_string(i) +
                                         " dimension " + std::to_string(d) + ": " + std::to_string(p.temp_position[d]));
            }
        }

        for (int d = 0; d < 2; d++) {
            if (std::isnan(p.velocity[d]) || std::isinf(p.velocity[d])) {
                throw std::runtime_error("NaN/Inf in velocity of particle " + std::to_string(i) +
                                         " dimension " + std::to_string(d) + ": " + std::to_string(p.velocity[d]));
            }
            if (std::isnan(p.temp_velocity[d]) || std::isinf(p.temp_velocity[d])) {
                throw std::runtime_error("NaN/Inf in temp_velocity of particle " + std::to_string(i) +
                                         " dimension " + std::to_string(d) + ": " + std::to_string(p.temp_velocity[d]));
            }
        }

        if (std::isnan(p.density) || std::isinf(p.density)) {
            throw std::runtime_error("NaN/Inf in density of particle " + std::to_string(i));
        }
        if (std::isnan(p.temp_density) || std::isinf(p.temp_density)) {
            throw std::runtime_error("NaN/Inf in temp_density of particle " + std::to_string(i));
        }

        double phi_val = p.phi();
        if (std::isnan(phi_val) || std::isinf(phi_val)) {
            throw std::runtime_error("NaN/Inf in phi of particle " + std::to_string(i));
        }
        double temp_phi_val = p.temp_phi();
        if (std::isnan(temp_phi_val) || std::isinf(temp_phi_val)) {
            throw std::runtime_error("NaN/Inf in temp_phi of particle " + std::to_string(i));
        }

        if (std::isnan(p.h) || std::isinf(p.h) || p.h <= 0.0) {
            throw std::runtime_error("Invalid h of particle " + std::to_string(i) + ": " + std::to_string(p.h));
        }

        for (int d = 0; d < 4; d++) {
            if (std::isnan(p.sigma[d]) || std::isinf(p.sigma[d])) {
                throw std::runtime_error("NaN/Inf in sigma[" + std::to_string(d) + "] of particle " +
                                         std::to_string(i) + ": " + std::to_string(p.sigma[d]));
            }
        }

        // Check Beta vector
        for (int d = 0; d < 3; d++) {
            if (std::isnan(p.Beta[d]) || std::isinf(p.Beta[d])) {
                throw std::runtime_error("NaN/Inf in Beta[" + std::to_string(d) + "] of particle " +
                                         std::to_string(i) + ": " + std::to_string(p.Beta[d]));
            }
        }
    }
}


int main()
{   
    // Particle spacing.
    double Spacing = 0.00125;

    // Sloped boundary parameters.
    double Boundary_Spacing = Spacing;
    double x0 = 2.5;
    double y0 = 0;
    double Slope = 0;
    double x_end = 3.5;

    // Smoothing length (half of kernel support radius), set to 1.5x the initial particle spacing.
    double Smoothing_Length = 1.3 * Spacing; 

    // Particle position initialisation parameters.
    double x_start = 2.85;
    double x_final = 3.15;
    double y_start = Spacing;
    double y_final = Spacing + 0.15;

    int H_Boundary_Particles = 3 * Calculate_Horizontal_Boundary_Particles(x0, x_end, Boundary_Spacing); // 3 Horizontal layers.
    //int V_Boundary_Particles = 6 * Calculate_Vertical_Boundary_Particles(y0 - 2 * Boundary_Spacing, y_final, Boundary_Spacing); // 6 vertical layers.
    int Boundary_Particles = H_Boundary_Particles; // Total number of boundary particles.
    int Dynamic_Particles = Calculate_Dynamic_Particles(x_start, x_final, y_start, y_final, Spacing);

    int Total_Particles = Dynamic_Particles + Boundary_Particles;

    std::cout << "Simulation size: " << Total_Particles << " total particles. Number of dynamic particles: " << Dynamic_Particles << "\n";
    
    std::vector<Particle> Particles(Total_Particles); // Initialise particles array.

    // Initialise a sloped boundary consisting of a preset number of particles with prescribed spacing and start point (x0,y0), slope theta (in radians).
    Initialise_Horizontal_Boundary(Particles, 0, H_Boundary_Particles / 3, Boundary_Spacing, x0, y0); // First layer.
    Initialise_Horizontal_Boundary(Particles, H_Boundary_Particles / 3, H_Boundary_Particles / 3, Boundary_Spacing, x0 , y0 - Boundary_Spacing); // Second layer.
    Initialise_Horizontal_Boundary(Particles, 2 * H_Boundary_Particles / 3, H_Boundary_Particles / 3, Boundary_Spacing, x0, y0 - 2 * Boundary_Spacing); // Third layer.

    // Initialise vertical boundaries.
    /*
    Initialise_Vertical_Boundary(Particles, H_Boundary_Particles, V_Boundary_Particles / 6, Boundary_Spacing, x0 - Boundary_Spacing, y0 - 2 * Boundary_Spacing); // Left vertical walls.
    Initialise_Vertical_Boundary(Particles, H_Boundary_Particles + V_Boundary_Particles / 6, V_Boundary_Particles / 6, Boundary_Spacing, x0 - 2 * Boundary_Spacing, y0 - 2 * Boundary_Spacing);
    Initialise_Vertical_Boundary(Particles, H_Boundary_Particles + 2 * V_Boundary_Particles / 6, V_Boundary_Particles / 6, Boundary_Spacing, x0 - 3 * Boundary_Spacing, y0 - 2 * Boundary_Spacing);
    Initialise_Vertical_Boundary(Particles, H_Boundary_Particles + 3 * V_Boundary_Particles / 6, V_Boundary_Particles / 6, Boundary_Spacing, x_end, y0 - 2 * Boundary_Spacing); // Right vertical walls.
    Initialise_Vertical_Boundary(Particles, H_Boundary_Particles + 4 * V_Boundary_Particles / 6, V_Boundary_Particles / 6, Boundary_Spacing, x_end + Boundary_Spacing, y0 - 2 * Boundary_Spacing);
    Initialise_Vertical_Boundary(Particles, H_Boundary_Particles + 5 * V_Boundary_Particles / 6, V_Boundary_Particles / 6, Boundary_Spacing, x_end + 2 * Boundary_Spacing, y0 - 2 * Boundary_Spacing);
    */

    // Initialise the boundary particles from index 0 to the number of boundary particles.
    Initialise_Positions_On_Plane(Particles, Boundary_Particles, Spacing, x_start, x_final, y0, y_start, y_final, Dynamic_Particles);

    // Particle and grain parameter, position, and velocity initialisation:

    // Grain parameters:
    double Grain_Density = 2500; // Intrinsic grain density in KG/M^3;
    double Grain_Diameter = 0.125 * 1e-3; // Typical grain diameter in M (0.125 mm).
    double Static_Friction = 0.577; // Empirical static friction coefficient.
    double Dynamic_Friction = 0.9; // Empirical dynamic friction coefficient.
    double Reference_Inertial_Number = 0.279; // Empirical constant;
    double I_star = 0.279; // Material dependent parameter - controls the effect of the inertial number on the packing fraction.
    double Critical_Solids_Fraction = 0.817; // Jamming point in terms of solids volume fraction.
    double Minimum_Solids_Fraction = 0.3; // Minimum amount of granular material needed to remain in the dense flow regime.
    const double Psi_Min = 1.04 * Grain_Diameter / (y_final - y_start); // Numerically safe lower bound on pressure denominator.
    double epsilon = (Psi_Min * (Critical_Solids_Fraction - Minimum_Solids_Fraction)) / (I_star + Psi_Min);
    double Max_Density = (Critical_Solids_Fraction - epsilon) * Grain_Density; // Define the maximum and minimum permissible bulk densities.
    double Min_Density = (Minimum_Solids_Fraction + epsilon) * Grain_Density;

    Initialise_Grain_Parameters(Particles, Grain_Density, Grain_Diameter, Static_Friction, Dynamic_Friction, 
                                Reference_Inertial_Number, Critical_Solids_Fraction, I_star);

    // Boundary SPH parameters.
    double Boundary_Density = 2030; // Assume the boundary has the same initial density as the initial bulk flow.
    Initialise_Boundary_Particle_Parameters(Particles, Boundary_Particles, Boundary_Density, Smoothing_Length, Spacing);

    // SPH parameters:
    double Bulk_Density_t0 = 2030; // Initial bulk density of the test volume.
    Initialise_SPH_Particle_Parameters(Particles, Boundary_Particles, Bulk_Density_t0, Smoothing_Length, Spacing);

    // Initialise map with kernel support radius 2h and radius increase factor tau. 
    const double Support_Radius = 2 * Smoothing_Length;
    const double tau = 1.05; // Chosen to be in the interval [1.0, 1.1].
    Spatial_Hash map(Support_Radius, tau);

    // Map update parameters.
    const double Skin = (tau - 1.0) * Support_Radius;

    // Initialise time step size.
    double dt = 1e-6;

    // Compute initial sound speed c0. 
    double phi_max = Critical_Solids_Fraction; // Maximum packing fraction.
    double phi_min = Minimum_Solids_Fraction; // Minimum packing fraction.
    double phi = Bulk_Density_t0 / Grain_Density; // Current packing fraction.
    double E_min = 1e7; // Young's modulus of loose sand.
    double E_max = 8e7; // Young's modulus of dense sand.
    double E = E_min + (phi - phi_min) / (phi_max - phi_min) * (E_max - E_min); // Linearly interpolated Young's modulus.
    double c0 = sqrt(E / Bulk_Density_t0); // Initial sound speed.

    // Initialise time and number of iterations.
    double t = 0;
    int n = 0;

    // Start timing
    auto start_time = std::chrono::high_resolution_clock::now();

    while(n <= 50000)
    {
        // -------------------
        // PREDICTOR STEPS
        // -------------------

        // Initialise maximum post map-update displacement.
        double delta;

        // Compute predictor stepsize.
        dt = Compute_Predictor_dt_and_Map_Update_Displacement(Particles, Boundary_Particles, Smoothing_Length, c0, delta);

        // Update map if the maximum displacement is greater than half the skin.
        if (0.25 * Skin * Skin <= delta || n == 0)
        {
            // Populate the map.
            map.Create_Map(Particles);

            // Locate particle neighbours in an extended radius.
            Find_Neighbours(Particles, map);
        }

        Compute_L_matrices_and_Beta_Vectors(Particles, Boundary_Particles);

        Compute_Wall_Velocity_and_Density(Particles, Boundary_Particles, Min_Density, Max_Density);

        Compute_Physics_Update_Quantities(Particles, Boundary_Particles);

        Compute_Sound_Speeds(Particles, Boundary_Particles);

        if(n % 5 == 0) Regularise_Strain_Rate_MLS(Particles, Boundary_Particles);

        Compute_Stress(Particles, Boundary_Particles);
        Compute_Boundary_Stress(Particles, Boundary_Particles, Slope);

        if (n % 5 == 0) Regularise_Stress_MLS(Particles, Boundary_Particles);

        Predict_Velocity_Position_and_Density(Particles, Boundary_Particles, dt, Slope, Min_Density, Max_Density, 2);

        // -------------------
        // CORRECTOR STEPS
        // -------------------

        // Initialise maximum post temporary map-update displacement.
        double temp_delta;

        // Compute stepsize.
        dt = Compute_Corrector_dt_and_Map_Update_Displacement(Particles, Boundary_Particles, Smoothing_Length, c0, temp_delta);

        // Update map if the maximum displacement is greater than half the skin.
        if (0.25 * Skin * Skin <= temp_delta || n == 0)
        {
            // Populate the map.
            map.Create_Temp_Map(Particles);

            // Locate particle neighbours in an extended radius.
            Find_Temp_Neighbours(Particles, map);
        }

        Compute_Temp_L_matrices_and_Beta_Vectors(Particles, Boundary_Particles);

        Compute_Temp_Wall_Velocity_and_Density(Particles, Boundary_Particles, Min_Density, Max_Density);

        Compute_Temp_Physics_Update_Quantities(Particles, Boundary_Particles);

        Compute_Temp_Sound_Speeds(Particles, Boundary_Particles);

        if(n % 5 == 0) Regularise_Temp_Strain_Rate_MLS(Particles, Boundary_Particles);

        Compute_Predicted_Stress(Particles, Boundary_Particles);
        Compute_Temp_Boundary_Stress(Particles, Boundary_Particles, Slope);

        if (n % 5 == 0) Regularise_Temp_Stress_MLS(Particles, Boundary_Particles);

        Correct_Velocity_Position_and_Density(Particles, Boundary_Particles, dt, Slope, Min_Density, Max_Density, 2);

        // -------------------
        // PARTICLE SHIFTING
        // -------------------

        double shift_delta = Compute_Map_Update_Displacement(Particles, Boundary_Particles);

        // Update map if the maximum displacement is greater than half the skin.
        if (0.25 * Skin * Skin <= shift_delta)
        {
            // Populate the map.
            map.Create_Map(Particles);

            // Locate particle neighbours in an extended radius.
            Find_Neighbours(Particles, map);
        }
        
        Compute_L_matrices(Particles, Boundary_Particles);

        Sort_Particles(Particles, Boundary_Particles);
        Shift_Particles(Particles, Boundary_Particles, Spacing, Smoothing_Length, dt);
        Correct_Shifted_Particle_Physics(Particles, Boundary_Particles);

        // -------------------
        // OUTPUT
        // -------------------

        if (n % 5000 == 0)
        {
            std::ofstream file("particles" + std::to_string(n) + ".dat");

            // Print the time once at the top of the file
            for (size_t i = Boundary_Particles; i < Total_Particles; i++) 
            {
                file << Particles[i].position[0] << "  "
                    << Particles[i].position[1] << "  "
                    << Particles[i].Pressure << "  "
                    << sqrt(Scnd_Inv_Sq(Particles[i].sigma)) << "  "
                    << sqrt(Scnd_Inv_Sq(Particles[i].S)) << "  "
                    << Particles[i].density << "  "
                    << Compute_Speed(Particles[i].velocity) << "  "
                    << t << "\n ";
            }

            file.close();
        }

        // Update physical time and the number of iterations.
        t += dt;
        n++;
    }

    // End timing
    auto end_time = std::chrono::high_resolution_clock::now();

    // Compute duration
    std::chrono::duration<double> elapsed = end_time - start_time;

    // Output total time
    std::cout << "Simulation completed in " << elapsed.count() << " seconds." << std::endl;

    return 0;
}




